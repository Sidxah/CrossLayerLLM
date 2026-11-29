"""Run this first on the GPU machine: it says whether the software stack can use the card.

    python scripts/check_env.py

The Tesla V100 (Volta architecture, compute capability 7.0) is no longer
supported by recent CUDA builds, so a wrong PyTorch wheel installs fine and
then fails at the first GPU call. This script makes that visible at once.
"""

import platform
import subprocess
import sys

import torch
import transformers

print("python      ", platform.python_version())
print("glibc       ", platform.libc_ver()[1])
print("torch       ", torch.__version__, "| built for CUDA", torch.version.cuda)
print("transformers", transformers.__version__)

if not torch.cuda.is_available():
    sys.exit("No CUDA GPU visible. On a cluster, run this inside a GPU job.")

major, minor = torch.cuda.get_device_capability(0)
arch = f"sm_{major}{minor}"
total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
driver = subprocess.run(
    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
    capture_output=True, text=True,
).stdout.strip()

print("gpu         ", torch.cuda.get_device_name(0), f"| {total_gb:.1f} GB | driver {driver}")
print("capability  ", f"{major}.{minor} ({arch})")
print("wheel archs ", " ".join(torch.cuda.get_arch_list()))
print("native bf16 ", torch.cuda.is_bf16_supported(including_emulation=False))

if arch not in torch.cuda.get_arch_list():
    sys.exit(f"FAIL: this PyTorch wheel has no kernels for {arch}. Install the cu126 wheel (see README).")

# One real FP16 computation on the card, the dtype used by every benchmark.
a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
if not torch.isfinite(a @ a).all():
    sys.exit("FAIL: FP16 matmul returned non-finite values.")
print("OK: FP16 matmul runs on this GPU.")
