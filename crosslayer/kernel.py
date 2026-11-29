"""Stage 5 - one hand-written GPU kernel.

At batch 1, decoding is a chain of matrix-vector products y = W x, and the
roofline model says each one is limited by the bytes of W that must be read.
Storing W as 8-bit integers halves those bytes compared with FP16. PyTorch has
no matrix-vector product on int8 weights, so this file writes one in CUDA: the
kernel reads the int8 weights, converts them on the fly and multiplies.

Two versions of the kernel are compared with PyTorch in FP32 and FP16:
    matvec_bytes  each thread reads the weights one byte at a time
    matvec_words  each thread reads four weights at a time, as one 32-bit word

Usage:
    python -m crosslayer.kernel --model Qwen/Qwen2.5-1.5B-Instruct
"""

import argparse
import csv
import json
from pathlib import Path

import cupy
import numpy
import torch

from crosslayer.bench import load_model, now

SOURCE = r"""
// y = scale * (W x), W stored row by row as int8.
// A warp is a group of 32 threads that run together: here one warp computes
// one row of y. Each thread sums one part of the row, then the 32 partial
// sums are added up.

extern "C" __global__
void matvec_bytes(const signed char* W, const float* scale, const float* x,
                  float* y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;                       // position of the thread in its warp
    if (row >= rows) return;

    const signed char* w = W + (long long)row * cols;
    float sum = 0.0f;
    for (int j = lane; j < cols; j += 32)
        sum += w[j] * x[j];

    for (int offset = 16; offset > 0; offset /= 2)     // add the 32 partial sums
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) y[row] = sum * scale[row];
}

extern "C" __global__
void matvec_words(const signed char* W, const float* scale, const float* x,
                  float* y, int rows, int cols) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (row >= rows) return;

    const int* w = (const int*)(W + (long long)row * cols);
    float sum = 0.0f;
    for (int j = lane; j < cols / 4; j += 32) {
        int word = w[j];                               // four weights in one read
        const float* x4 = x + 4 * j;
        sum += (signed char)(word)       * x4[0] + (signed char)(word >> 8)  * x4[1]
             + (signed char)(word >> 16) * x4[2] + (signed char)(word >> 24) * x4[3];
    }

    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) y[row] = sum * scale[row];
}
"""

COLUMNS = ["matrix", "rows", "cols", "method", "bytes_per_weight", "time_ms", "bound_ms", "time_over_bound"]


def quantize(W):
    """Round each row of W to int8, with one scale per row: W ~ scale * W_int8."""
    scale = W.abs().amax(dim=1).float() / 127
    return torch.round(W.float() / scale[:, None]).to(torch.int8), scale


def time_ms(work, repeats=200):
    """Average time of one call, in milliseconds."""
    work()  # warm-up (the first call to a kernel also compiles it)
    start = now("cuda")
    for _ in range(repeats):
        work()
    return 1e3 * (now("cuda") - start) / repeats


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()

    bandwidth = json.loads(Path("results/roofs.json").read_text())["bandwidth"]
    module = cupy.RawModule(code=SOURCE)
    _, model = load_model(args.model, "cuda")

    # Two real matrices of the model: the largest one, and one of the MLP.
    matrices = {"output layer": model.lm_head.weight,
                "MLP gate, block 0": model.model.layers[0].mlp.gate_proj.weight}

    rows = []
    for name, W16 in matrices.items():
        n_rows, n_cols = W16.shape
        assert n_cols % 4 == 0, "matvec_words reads the weights four at a time"
        W8, scale = quantize(W16)
        x = torch.randn(n_cols, device="cuda")
        reference = (W8.float() * scale[:, None]) @ x

        # The kernels get the PyTorch tensors directly: CuPy reads the same GPU memory.
        y = cupy.empty(n_rows, dtype=cupy.float32)
        kernel_args = (cupy.asarray(W8), cupy.asarray(scale), cupy.asarray(x), y,
                       numpy.int32(n_rows), numpy.int32(n_cols))
        grid, block = ((n_rows + 7) // 8,), (256,)      # 256 threads = 8 warps = 8 rows per block

        methods = {}
        for kernel_name in ("matvec_bytes", "matvec_words"):
            kernel = module.get_function(kernel_name)
            methods[f"kernel {kernel_name}"] = (1, lambda kernel=kernel: kernel(grid, block, kernel_args))
            kernel(grid, block, kernel_args)
            error = (torch.as_tensor(y, device="cuda") - reference).abs().max() / reference.abs().max()
            assert error < 1e-3, f"{kernel_name} disagrees with PyTorch: relative error {error:.2e}"

        # PyTorch, as the model calls it: one row of activations through a linear layer.
        W32, x16 = W16.float(), x.half()[None]
        methods["PyTorch FP32"] = (4, lambda: torch.nn.functional.linear(x[None], W32))
        methods["PyTorch FP16"] = (2, lambda: torch.nn.functional.linear(x16, W16))

        for method, (bytes_per_weight, work) in methods.items():
            bound_ms = 1e3 * n_rows * n_cols * bytes_per_weight / bandwidth
            measured = time_ms(work)
            rows.append({"matrix": name, "rows": n_rows, "cols": n_cols, "method": method,
                         "bytes_per_weight": bytes_per_weight, "time_ms": measured,
                         "bound_ms": bound_ms, "time_over_bound": measured / bound_ms})
            print(f"{name:>18}  {method:<20} {bytes_per_weight} B/weight  "
                  f"{measured:7.3f} ms  bound {bound_ms:6.3f} ms  x{measured / bound_ms:.1f}", flush=True)

    out = Path("results") / "kernel.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
