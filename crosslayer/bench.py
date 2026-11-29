"""Stage 1 - benchmark harness.

For one model on one device, sweep a grid of (batch size, context length) and
measure where the time and the memory go:

  TTFT  time to first token    = prefill (one forward pass over the whole prompt)
  TPOT  time per output token  = one decode step (one new token, KV cache reused)
  throughput in tokens/s, for prefill and for decode
  peak GPU memory

Usage:
    python -m crosslayer.bench --model Qwen/Qwen2.5-1.5B-Instruct
"""

import argparse
import csv
import gc
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Any text works: the cost of a forward pass depends on the tensor shapes,
# not on what the tokens say. We repeat this paragraph to reach any length.
TEXT = (
    "A language model reads a sequence of tokens and predicts the next one. "
    "To generate text it repeats this step, feeding each new token back in. "
)

COLUMNS = [
    "model", "device", "dtype", "batch", "context", "new_tokens", "status",
    "ttft_ms", "tpot_ms", "tpot_p90_ms", "prefill_tok_s", "decode_tok_s", "peak_mem_gb",
]


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def now(device):
    """Current time, read only once the GPU has finished its queued work.

    GPU calls are asynchronous: model(x) returns before the result exists.
    Without this wait we would time the launch of the work, not the work.
    """
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
    return time.perf_counter()


def load_model(model_id, device, quantize=None):
    """Load the model in FP16, or with its weights quantized to "int8" or "4bit"."""
    # The V100 has tensor cores for FP16 but not for BF16, and many checkpoints
    # are stored in BF16: the dtype must be set by hand, never left on "auto".
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if quantize is None:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    else:
                # bitsandbytes stores the weights of the linear layers as small integers.
        # In 4-bit they are converted back to FP16 at every forward pass; in
        # 8-bit the product itself is done on integers.
        if quantize == "int8":
            config = BitsAndBytesConfig(load_in_8bit=True)
        else:
            config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                        bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, quantization_config=config, device_map={"": device})
    return tokenizer, model.eval()


def make_prompt(tokenizer, batch, context, device):
    """A (batch, context) tensor of token ids, exactly `context` tokens per row.

    Every row is the same prompt, so no padding is needed and the measured
    length is exact.
    """
    ids = tokenizer(TEXT, add_special_tokens=False).input_ids
    ids = (ids * (context // len(ids) + 1))[:context]
    return torch.tensor([ids] * batch, device=device)


@torch.inference_mode()
def generate_timed(model, prompt, new_tokens):
    """Greedy generation written by hand, so that each phase can be timed.

    Returns (generated tokens, TTFT in seconds, list of decode step times).
    The end-of-sequence token is ignored: every run produces exactly
    `new_tokens` tokens, which keeps runs comparable.
    """
    device = prompt.device.type

    # Prefill: the whole prompt goes through the model once. This fills the
    # KV cache and gives the first token. Only the last position's logits are
    # needed, so we ask the model not to compute the others.
    start = now(device)
    out = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    previous = now(device)
    ttft = previous - start

    # Decode: one token in, one token out. The prompt is not recomputed,
    # its keys and values are read back from the cache. The cache grows by
    # torch.cat, so each step also copies it whole: TPOT includes that copy.
    tokens, step_times = [token], []
    for _ in range(new_tokens - 1):
        out = model(input_ids=token, cache=out.cache, use_cache=True)
        token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        tokens.append(token)
        current = now(device)
        step_times.append(current - previous)
        previous = current

    return torch.cat(tokens, dim=1), ttft, step_times


def reset_memory(device):
    # Free what the finished cell left behind, so the next cell starts clean.
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def measure(model, prompt, new_tokens, warmup, repeats):
    """Time one (batch, context) cell and return its metrics."""
    device = prompt.device.type
    batch, context = prompt.shape

    # The first runs pay one-time costs (kernel loading, memory allocation).
    for _ in range(warmup):
        generate_timed(model, prompt, new_tokens)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ttfts, steps = [], []
    for _ in range(repeats):
        _, ttft, step_times = generate_timed(model, prompt, new_tokens)
        ttfts.append(ttft)
        steps.extend(step_times)

    ttft = statistics.median(ttfts)
    tpot = statistics.median(steps)
    return {
        "ttft_ms": 1e3 * ttft,
        "tpot_ms": 1e3 * tpot,
        # quantiles(n=10) returns the 9 cut points between deciles; the last is the 90th percentile.
        "tpot_p90_ms": 1e3 * statistics.quantiles(steps, n=10)[-1],
        "prefill_tok_s": batch * context / ttft,
        "decode_tok_s": batch / tpot,
        # Peak of tensors allocated by PyTorch: weights + KV cache + activations.
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None,
    }


def markdown_table(rows):
    columns = COLUMNS[3:]  # model, device and dtype are the same on every row

    def cell(value):
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:,.1f}" if value >= 100 else f"{value:.2f}"
        return str(value)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---:|" * len(columns)]
    lines += ["| " + " | ".join(cell(row[c]) for c in columns) + " |" for row in rows]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--context", type=int, nargs="+", default=[128, 512, 1024, 2048])
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--quantize", choices=["int8", "4bit"], help="quantize the weights (default: FP16)")
    parser.add_argument("--out", type=Path, help="CSV path (default: results/bench_<model>_<device>.csv)")
    args = parser.parse_args()

    device = pick_device()
    tokenizer, model = load_model(args.model, device, args.quantize)
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else device
    dtype = args.quantize or str(model.dtype).removeprefix("torch.")
    print(f"{args.model} on {device_name}, {dtype}, weights {model.get_memory_footprint() / 1e9:.2f} GB")

    suffix = f"_{args.quantize}" if args.quantize else ""
    out = args.out or Path("results") / f"bench_{args.model.split('/')[-1]}_{device}{suffix}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for context in args.context:
        if context + args.new_tokens > model.config.max_position_embeddings:
            print(f"context {context}: longer than the model's maximum, skipped")
            continue
        for batch in args.batch:
            row = dict.fromkeys(COLUMNS)
            row.update(model=args.model, device=device_name, dtype=dtype,
                       batch=batch, context=context, new_tokens=args.new_tokens, status="ok")
            try:
                prompt = make_prompt(tokenizer, batch, context, device)
                row.update(measure(model, prompt, args.new_tokens, args.warmup, args.repeats))
            except torch.OutOfMemoryError:
                row["status"] = "oom"
            reset_memory(device)
            rows.append(row)
            # Rewritten after every cell: a run that dies keeps what it measured.
            with open(out, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            print(f"batch {batch:3d}  context {context:5d}  {row['status']}", flush=True)

    out.with_suffix(".md").write_text(markdown_table(rows) + "\n")

    print()
    print(markdown_table(rows))
    print(f"\nSaved {out} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
