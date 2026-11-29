"""Stage 2 - how much of a forward pass is the GPU actually working?

Stage 1 gives a wall-clock time per pass. Here the PyTorch profiler records
every kernel (small GPU program) that ran during the pass and how long it
took. The difference between the two is the time the GPU sat idle, waiting
for the CPU to prepare and launch the next kernel.

Usage:
    python -m crosslayer.breakdown --model Qwen/Qwen2.5-1.5B-Instruct
"""

import argparse
import csv
import statistics
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from crosslayer.bench import generate_timed, load_model, make_prompt

COLUMNS = ["batch", "context", "phase", "wall_ms", "gpu_ms", "gpu_share", "kernels"]
DECODE_STEPS = 16


def gpu_kernels(work):
    """Run work() under the profiler. Returns the kernels the GPU ran, in the order they ran."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        work()
    return [event for event in prof.events() if event.device_type == DeviceType.CUDA]


def busy(kernels):
    """Seconds the GPU spent running these kernels (the profiler counts in microseconds)."""
    return sum(kernel.self_device_time_total for kernel in kernels) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--context", type=int, nargs="+", default=[128, 1024, 4096])
    args = parser.parse_args()

    tokenizer, model = load_model(args.model, "cuda")

    rows = []
    for context in args.context:
        for batch in args.batch:
            prompt = make_prompt(tokenizer, batch, context, "cuda")

            # Wall-clock times without the profiler, as in stage 1 (the first call is a warm-up).
            generate_timed(model, prompt, 1 + DECODE_STEPS)
            _, ttft, step_times = generate_timed(model, prompt, 1 + DECODE_STEPS)

            # GPU work of a prefill alone, then of a prefill followed by decode
            # steps: the difference is the GPU work of the decode steps.
            prefill = gpu_kernels(lambda: generate_timed(model, prompt, 1))
            both = gpu_kernels(lambda: generate_timed(model, prompt, 1 + DECODE_STEPS))
            decode = both[len(prefill):]  # the same prefill comes first: what follows is decode
            prefill_gpu, prefill_kernels = busy(prefill), len(prefill)
            decode_gpu, decode_kernels = busy(decode) / DECODE_STEPS, len(decode) // DECODE_STEPS

            for phase, wall, gpu, kernels in (("prefill", ttft, prefill_gpu, prefill_kernels),
                                              ("decode", statistics.median(step_times), decode_gpu, decode_kernels)):
                rows.append({"batch": batch, "context": context, "phase": phase,
                             "wall_ms": 1e3 * wall, "gpu_ms": 1e3 * gpu,
                             "gpu_share": gpu / wall, "kernels": kernels})
                print(f"batch {batch:3d}  context {context:5d}  {phase:>7}  wall {1e3 * wall:8.2f} ms  "
                      f"GPU busy {1e3 * gpu:8.2f} ms ({gpu / wall:4.0%})  {kernels} kernels", flush=True)

    out = Path("results") / "breakdown.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
