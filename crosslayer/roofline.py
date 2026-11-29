"""Stage 2 - roofline model.

A forward pass does arithmetic (FLOPs) and moves bytes between memory and the
compute units. The GPU has a ceiling for each:

    peak       FLOP/s   how fast it computes
    bandwidth  bytes/s  how fast it moves data

so a pass that needs F FLOPs and M bytes cannot take less than
max(F / peak, M / bandwidth). The first term wins when there is a lot of
arithmetic per byte moved (compute-bound), the second when there is little
(memory-bound).

The bound is a floor, not a prediction. A measured time close to it means
that ceiling really limits the pass. A measured time many times above it
means neither ceiling does: the time goes elsewhere (see breakdown.py).

This script measures the two ceilings on the card, counts F and M for every
cell of a stage 1 table, compares the bound with the measured time, and draws
the roofline figure.

Usage:
    python -m crosslayer.roofline --bench results/bench_Qwen2.5-1.5B-Instruct_cuda.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from transformers import AutoConfig

from crosslayer.bench import now

DATASHEET = {"peak": 130e12, "bandwidth": 1134e9}  # Tesla V100S, FP16 tensor cores, from NVIDIA

COLUMNS = ["batch", "context", "phase", "flops", "bytes", "intensity",
           "limit", "bound_ms", "measured_ms", "measured_over_bound"]


def count(config, batch, new, past, value_bytes=2):
    """FLOPs and bytes one forward pass cannot avoid: the least it has to do.

    Each of the `batch` sequences feeds `new` tokens to the model while `past`
    tokens already sit in its KV cache:
        prefill      new = context, past = 0
        decode step  new = 1,       past = context
    `value_bytes` is the size of one number: 2 in FP16.

    The real code moves more (each decode step also copies the whole KV cache,
    see bench.py), so the bound built on these counts is optimistic.
    """
    d = config.hidden_size
    ff = config.intermediate_size
    layers = config.num_hidden_layers
    kv = config.num_key_value_heads * (d // config.num_attention_heads)  # width of the keys, and of the values
    tokens = batch * new

    # Weights of one block: q and o (d x d), k and v (d x kv), three MLP matrices (d x ff).
    block_weights = 2 * d * d + 2 * d * kv + 3 * d * ff
    # The output matrix (d x vocabulary) is applied to one position per sequence.
    head_weights = d * config.vocab_size

    # A matrix of n weights applied to one token costs n multiplications and n additions.
    flops = 2 * layers * block_weights * tokens + 2 * head_weights * batch
    # Attention: each new token is scored against the past tokens and the new
    # tokens up to itself (the causal mask hides the later ones, and the
    # attention kernel PyTorch uses on this card skips them). One pair costs
    # 2 * d FLOPs for the score and 2 * d to mix in the value.
    flops += layers * 4 * d * batch * new * (2 * past + new + 1) // 2

    # Every weight has to be read at least once per pass, whatever the number of tokens.
    weights = (layers * block_weights + head_weights) * value_bytes
    # Attention has to read the keys and the values of all past + new tokens.
    kv_cache = layers * 2 * kv * batch * (past + new) * value_bytes
    # Each matrix reads its input and writes its output, for every token:
    # q, o: 4 d    k, v: 2 d + 2 kv    MLP up and gate: 2 d + 2 ff    MLP down: ff + d
    # Not counted: norms, the activation function, residual additions and rotary
    # embedding are separate kernels that move several times as many bytes
    # again, so the real intensity of a large prefill is up to 4 times lower.
    activations = layers * (9 * d + 2 * kv + 3 * ff) * tokens * value_bytes

    return flops, weights + kv_cache + activations


def measure_roofs():
    """The two ceilings as PyTorch reaches them on this card: the best speed of
    one big FP16 matrix product and of one big copy. They sit below the
    datasheet values, which are the limits of the hardware itself."""

    def best_time(work, repeats=10):
        work()  # warm-up
        times = []
        for _ in range(repeats):
            start = now("cuda")
            work()
            times.append(now("cuda") - start)
        # A ceiling is the best the card can do: keep the fastest run, not the median.
        return min(times)

    # Bandwidth: copy 4 GB. Every byte is read once and written once.
    source = torch.zeros(4 * 10**9, dtype=torch.uint8, device="cuda")
    target = torch.empty_like(source)
    bandwidth = 2 * source.nbytes / best_time(lambda: target.copy_(source))
    del source, target

    # Compute: multiply two n x n matrices in FP16, which costs 2 n^3 FLOPs.
    peak = 0
    for n in (4096, 8192, 16384):
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        peak = max(peak, 2 * n**3 / best_time(lambda: a @ a))

    return {"peak": peak, "bandwidth": bandwidth}


def draw(rows, roofs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface = "#0b0b0b", "#898781", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor=surface)
    ax.set_facecolor(surface)

    # The roof: performance cannot exceed min(peak, bandwidth * intensity).
    x = [10 ** (i / 20) for i in range(-10, 81)]
    for name, roof, style in (("roof, measured on the card", roofs, dict(color=ink, lw=2)),
                              ("roof, datasheet", DATASHEET, dict(color=muted, lw=1, ls="--"))):
        y = [min(roof["peak"], roof["bandwidth"] * xi) / 1e12 for xi in x]
        ax.plot(x, y, label=name, **style)

    for phase, color, marker in (("prefill", "#2a78d6", "o"), ("decode", "#eb6834", "s")):
        points = [r for r in rows if r["phase"] == phase]
        ax.scatter([r["intensity"] for r in points],
                   [r["flops"] / r["measured_ms"] / 1e9 for r in points],  # FLOPs per ms -> TFLOP/s
                   color=color, marker=marker, s=28, edgecolor=surface, linewidth=0.8,
                   label=f"{phase}, one point per (batch, context)", zorder=3)

    # Name the two ends of the decode series: its intensity grows with the batch size.
    decode = sorted((r for r in rows if r["phase"] == "decode"), key=lambda r: r["intensity"])
    for r in (decode[0], decode[-1]):
        ax.annotate(f"batch {r['batch']}", (r["intensity"], r["flops"] / r["measured_ms"] / 1e9),
                    textcoords="offset points", xytext=(10, -12), color=ink, fontsize=9)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOPs per byte moved)", color=ink)
    ax.set_ylabel("performance reached (TFLOP/s)", color=ink)
    ax.grid(True, which="major", color=muted, alpha=0.25, linewidth=0.6)
    ax.tick_params(colors=muted, labelcolor=ink)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(muted)
    ax.legend(frameon=False, loc="lower right", labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bench", type=Path, required=True, help="CSV written by crosslayer.bench")
    args = parser.parse_args()
    results = args.bench.parent

    # The ceilings can only be measured on the GPU. They are saved, so that the
    # table and the figure can be rebuilt on a machine without one.
    roofs_file = results / "roofs.json"
    if torch.cuda.is_available():
        roofs = measure_roofs()
        roofs_file.write_text(json.dumps(roofs, indent=2) + "\n")
    elif roofs_file.exists():
        roofs = json.loads(roofs_file.read_text())
    else:
        sys.exit(f"No GPU here and no {roofs_file}: run this once on the GPU machine.")
    print(f"peak {roofs['peak'] / 1e12:.1f} TFLOP/s, bandwidth {roofs['bandwidth'] / 1e9:.0f} GB/s")

    bench = [row for row in csv.DictReader(open(args.bench)) if row["status"] == "ok"]
    config = AutoConfig.from_pretrained(bench[0]["model"])

    rows = []
    for cell in bench:
        batch, context = int(cell["batch"]), int(cell["context"])
        for phase, new, past, measured_ms in (("prefill", context, 0, float(cell["ttft_ms"])),
                                              ("decode", 1, context, float(cell["tpot_ms"]))):
            flops, moved = count(config, batch, new, past)
            compute_ms = 1e3 * flops / roofs["peak"]
            memory_ms = 1e3 * moved / roofs["bandwidth"]
            bound_ms = max(compute_ms, memory_ms)
            rows.append({
                "batch": batch, "context": context, "phase": phase,
                "flops": flops, "bytes": moved, "intensity": flops / moved,
                "limit": "compute" if compute_ms > memory_ms else "memory",
                "bound_ms": bound_ms, "measured_ms": measured_ms,
                "measured_over_bound": measured_ms / bound_ms,
            })

    with open(results / "roofline.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    draw(rows, roofs, results / "roofline.png")

    print(f"\n{'batch':>5} {'context':>7} {'phase':>8} {'limit':>8} {'bound ms':>9} {'measured ms':>12} {'ratio':>6}")
    for r in rows:
        print(f"{r['batch']:5d} {r['context']:7d} {r['phase']:>8} {r['limit']:>8} "
              f"{r['bound_ms']:9.2f} {r['measured_ms']:12.2f} {r['measured_over_bound']:6.1f}")
    print(f"\nSaved {results / 'roofline.csv'} and {results / 'roofline.png'}")


if __name__ == "__main__":
    main()
