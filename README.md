# CrossLayerLLM

**One question:** when a small LLM (1 to 3 billion parameters) is served on a single
NVIDIA Tesla V100, where do the time and the memory go, and how do the choices made at
each layer of the stack (model, runtime, GPU kernels) interact?

The project answers it by measurement, one layer at a time.

The short version of the answer is in [What the five stages say together](#what-the-five-stages-say-together).
A 5-page report is in [docs/rapport](docs/rapport/rapport.pdf), and a course in French
that explains the prerequisites and every stage from scratch is in
[docs/cours](docs/cours/cours.pdf).

| Stage | What it does | Status |
|---|---|---|
| 1. Benchmark harness | time to first token, throughput and memory against batch size and context length | done, first table below |
| 2. Profiling and roofline | split prefill from decode, compare measured latency with what the hardware allows | done |
| 3. Quantization | FP16, INT8 and 4-bit: perplexity against latency and memory | done |
| 4. Runtimes | Hugging Face `transformers` against an inference engine (llama.cpp) | done |
| 5. One GPU kernel | a hand-written CUDA kernel compared with PyTorch | done |

## The hardware, and why it shapes everything

The card is a **Tesla V100S PCIe 32 GB** (*Volta* architecture, CUDA compute capability
7.0), in a university-hosted machine with an Intel Xeon Gold 6226R. Volta is old enough
that current software has started to drop it.

| Fact | Source | Consequence for this project |
|---|---|---|
| Tensor cores accelerate FP16 only: no BF16, no INT8 | NVIDIA documentation; `native bf16 False` measured on the card | models are loaded in FP16; quantized weights get no help from the tensor cores |
| 1,134 GB/s memory bandwidth, 130 TFLOPS FP16 peak | NVIDIA datasheet; PyTorch reaches 1,031 GB/s and 102.7 TFLOP/s on the card | the two ceilings of the roofline model in stage 2 |
| CUDA 13 removed Volta; PyTorch 2.14.1 built for CUDA 12.6 is the last official wheel with V100 kernels | PyTorch release notes; this wheel runs on the card | PyTorch is pinned and installed from a specific index |
| vLLM dropped the card from 0.20 on, SGLang requires newer GPUs | their documentation, not tried here | llama.cpp is the engine of stage 4 |

The exact environment of the runs is recorded in
[results/env_v100s.txt](results/env_v100s.txt).

## Install

On the V100 machine (Linux, no root needed), Python 3.12:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python scripts/check_env.py
```

The `--index-url` matters: a plain `pip install torch` gives a build with no kernels for
the V100. It installs without complaint and fails at the first GPU call.
`check_env.py` catches this.

On a Mac, for development only, `pip install torch==2.14.1` then the same
`requirements.txt`.

## Stage 1: the benchmark harness

```bash
python -m crosslayer.bench --model Qwen/Qwen2.5-1.5B-Instruct --context 128 512 1024 2048 4096

```

The whole harness is [crosslayer/bench.py](crosslayer/bench.py). It generates text with
a greedy loop written by hand, so that the two phases of generation can be timed
separately:

- **Prefill.** The whole prompt goes through the model in one forward pass. Its
  duration is the **time to first token (TTFT)**.
- **Decode.** Each further token costs one forward pass over a single token, the prompt
  being read back from the key-value (KV) cache. Its duration is the **time per output
  token (TPOT)**.

| Column | Definition |
|---|---|
| `ttft_ms` | median over the repeats of the prefill time, token ids already on the GPU |
| `tpot_ms`, `tpot_p90_ms` | median and 90th percentile of all decode step times |
| `prefill_tok_s` | batch × context / TTFT |
| `decode_tok_s` | batch / TPOT |
| `peak_mem_gb` | peak memory allocated by PyTorch tensors: weights, KV cache and activations |

Timings start once the token ids are on the GPU, so they leave out tokenization,
queueing and network, which a server-side TTFT would include. Every prompt in a batch has
exactly the requested length (no padding), and the end-of-sequence token is ignored so
that every run produces the same number of tokens.

`python -m pytest` checks that the hand-written loop produces exactly the tokens of
`model.generate()`.

## Results

### Stage 1: Qwen2.5-1.5B-Instruct, FP16, Hugging Face `transformers`, Tesla V100S

One run of the grid, 64 new tokens, 2 warm-up runs then 5 timed runs per cell. Nine of
the 30 cells are shown; the full table is in
[results/bench_Qwen2.5-1.5B-Instruct_cuda.md](results/bench_Qwen2.5-1.5B-Instruct_cuda.md).
The weights take 3.09 GB.

| batch | context | TTFT (ms) | TPOT (ms) | prefill (tok/s) | decode (tok/s) | peak memory (GB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 29 | 26.4 | 4,418 | 38 | 3.11 |
| 8 | 128 | 52 | 27.7 | 19,807 | 289 | 3.19 |
| 32 | 128 | 180 | 26.1 | 22,716 | 1,228 | 3.48 |
| 1 | 1024 | 55 | 32.8 | 18,591 | 31 | 3.20 |
| 8 | 1024 | 370 | 27.1 | 22,140 | 295 | 3.87 |
| 32 | 1024 | 1,486 | 26.7 | 22,049 | 1,197 | 6.20 |
| 1 | 4096 | 224 | 24.4 | 18,270 | 41 | 3.49 |
| 8 | 4096 | 1,749 | 27.0 | 18,733 | 297 | 6.20 |
| 32 | 4096 | 7,019 | 40.5 | 18,675 | 790 | 15.52 |

What the table shows:

- **A decode step costs about 26 ms whatever the batch size.** Going from 1 to 32
  sequences leaves the step time unchanged, so throughput grows 32-fold (38 to 1,228
  tokens/s). Reading the 3.09 GB of weights once at the datasheet bandwidth would take
  about 2.7 ms, so at batch 1 the step is roughly ten times slower than the memory bound.
  The GPU is not what limits decoding here. Stage 2 has to find where the 26 ms go.
- **Prefill saturates near 22,000 tokens/s** once a forward pass holds a few thousand
  tokens, then drops to about 18,700 at a context of 4,096.
- **Memory is the weights plus a part that grows with batch × context**: 3.1 GB for one
  short sequence, 15.5 GB for 32 sequences of 4,096 tokens.
- **Only the largest cell slows decoding** (40.5 ms at batch 32, context 4,096).
- **Some cells sit near 33 ms instead of 26 ms** (for example batch 1, context 1,024).
  A second run of the grid
  ([results/bench_Qwen2.5-1.5B-Instruct_cuda_run2.md](results/bench_Qwen2.5-1.5B-Instruct_cuda_run2.md))
  reproduces peak memory exactly in all 30 cells and TTFT within 1% in 27 of them (at
  most 3%, on the shortest passes). Its 33 ms cells are not the same: three scattered
  cells in the first run, the five context-4,096 cells for batches 1 to 16 in the
  second, measured one after the other. A given cell can be fast in one run and slow in
  the other, but two runs cannot tell a passing disturbance from an effect of long
  contexts. The cause was not identified.

### Stage 2: what the card allows, and where the time goes

```bash
python -m crosslayer.roofline --bench results/bench_Qwen2.5-1.5B-Instruct_cuda.csv
python -m crosslayer.breakdown
```

**The roofline model** ([crosslayer/roofline.py](crosslayer/roofline.py)). A forward pass
that needs F floating-point operations and moves M bytes cannot take less than
max(F / peak, M / bandwidth). The two ceilings were measured on the card with one large
FP16 matrix product and one large copy: **102.7 TFLOP/s** and **1,031 GB/s**. F and M are
counted from the shape of the model, as the least a pass has to do. The bound is a floor,
not a prediction: a measured time close to it means that ceiling limits the pass, a
measured time far above it means the time goes elsewhere.

![Roofline of the V100S with every measured cell](results/roofline.png)

| batch | context | phase | larger term | bound (ms) | measured (ms) | measured / bound |
|---:|---:|---|---|---:|---:|---:|
| 32 | 128 | prefill | compute | 105 | 180 | 1.7 |
| 32 | 1024 | prefill | compute | 864 | 1,486 | 1.7 |
| 32 | 4096 | prefill | compute | 3,793 | 7,019 | 1.9 |
| 1 | 128 | decode | memory | 3.0 | 26.4 | 8.8 |
| 32 | 128 | decode | memory | 3.2 | 26.1 | 8.2 |
| 32 | 4096 | decode | memory | 6.7 | 40.5 | 6.0 |

All 60 rows are in [results/roofline.csv](results/roofline.csv).

**The profiler** ([crosslayer/breakdown.py](crosslayer/breakdown.py)) records every GPU
kernel that runs during a pass. Summing their durations gives the time the GPU was
working; the rest of the wall-clock time, it was waiting.

| batch | context | phase | wall (ms) | GPU working (ms) | share | kernels per pass |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 128 | prefill | 28.2 | 18.7 | 66% | 1,396 |
| 32 | 1024 | prefill | 1,467 | 1,470 | 100% | 1,226 |
| 1 | 128 | decode | 25.7 | 8.3 | 32% | 1,339 |
| 32 | 128 | decode | 31.8 | 12.8 | 40% | 1,311 |
| 1 | 4096 | decode | 30.5 | 15.8 | 52% | 1,339 |
| 32 | 4096 | decode | 41.3 | 40.7 | 99% | 1,311 |

What the two tables show:

- **Prefill is compute-bound, as the model says.** Once a pass holds 4,096 tokens or
  more, the measured time is 1.7 to 1.9 times the compute bound, and the GPU works for the
  whole pass.
- **Decode is memory-bound on paper, and overhead-bound in this runtime.** At batch 1 the
  step has to read 3.09 GB of weights, which the card can do in 3.0 ms. It takes 26 ms.
  The profiler shows where it goes: at a context of 128 the GPU works about 8.3 ms per
  step and waits the rest of the time, while the CPU prepares and launches about 1,340
  small kernels one after the other (about 13 microseconds of waiting per kernel). The
  number of kernels does not depend on the batch size, which fits the constant step
  time of stage 1.
- **Even the time the GPU does work, 8.3 ms, is 2.8 times the memory bound.** What that
  gap is made of has not been measured.
- **At batch 32 and a context of 4,096 the GPU works for 99% of the step** (41 ms), so
  that cell is no longer limited by the CPU. The bound there is 6.7 ms.

Limits of these numbers. The profiler table was measured in a later session than the
stage 1 grid, on the same card. Its wall times come from 16 decode steps and are higher
in some cells (26 to 41 ms) than the 26 ms of stage 1; the GPU working times are the
part to rely on. The share above 100% in one row comes from the two columns being
measured in different runs.

### Stage 3: quantization

```bash
python -m crosslayer.perplexity                    # FP16
python -m crosslayer.perplexity --quantize int8
python -m crosslayer.perplexity --quantize 4bit
python -m crosslayer.bench --quantize 4bit --batch 1 8 32 --context 128 1024 --new-tokens 32 --warmup 1 --repeats 3 --out results/quant_4bit.csv

```

The weights of the linear layers are quantized with `bitsandbytes` (8-bit, and 4-bit
NF4). Perplexity is measured on the test split of WikiText-2, in non-overlapping windows
of 2,048 tokens (298,862 scored tokens), with
[crosslayer/perplexity.py](crosslayer/perplexity.py).

| weights | size of the weight tensors (GB) | perplexity | change |
|---|---:|---:|---:|
| FP16 | 3.09 | 9.65 | |
| INT8 | 1.78 | 9.70 | +0.5% |
| 4-bit | 1.12 | 10.42 | +8.0% |

- **INT8 costs almost nothing in quality** and removes 42% of the weight memory.
- **4-bit costs 8% more perplexity** for a weight memory about 61% smaller. The table
  says 64% because the sizes are a sum over the weight tensors, which leaves out the
  scale factors the 4-bit format keeps beside them (4 bytes per 64 weights, 0.08 GB by
  calculation).
- **Memory does not shrink by 2 and by 4**, because the 233-million-parameter embedding
  table (0.47 GB) is not quantized.

Latency and measured peak memory, on a reduced grid (32 new tokens, 1 warm-up run, 3
timed runs; full tables in `results/quant_*.md`):

| weights | TPOT, batch 1 (ms) | decode, batch 32 (tok/s) | TTFT, 32 × 1,024 tokens (ms) | peak memory, batch 1 (GB) |
|---|---:|---:|---:|---:|
| FP16 | 24.8 | 1,212 | 1,485 | 3.11 |
| INT8 | 114.8 | 256 | 2,640 | 1.81 |
| 4-bit | 36.5 | 674 | 1,494 | 1.26 |

The first, second and last columns are at a context of 128.

- **In this runtime both quantized models are slower.** A decode step takes 4.6 times
  longer in INT8, and 1.5 times longer in 4-bit at batch 1 (1.8 times from batch 8 on,
  47.5 ms).
- **Prefill suffers less in 4-bit**: the same time as FP16 on a large pass (1,494 against
  1,485 ms), 1.8 times slower in INT8.
- **The measured peak memory confirms the saving**: 3.11 GB in FP16, 1.81 GB in INT8
  (42% less), 1.26 GB in 4-bit (59% less).

Why the quantized models are slower was not measured. It fits what stage 2 found:
decoding here is limited by the number of kernels launched, and a quantized layer adds
work to every matrix instead of removing any.

### Stage 4: the same model in llama.cpp

```bash
bash scripts/llamacpp.sh
```

[scripts/llamacpp.sh](scripts/llamacpp.sh) builds llama.cpp for the V100 with a CUDA 12.4
compiler installed in user space (the system compiler, CUDA 13.4, cannot target the
card), downloads the model as GGUF files in three precisions and runs `llama-bench` and
`llama-batched-bench`. The commit of llama.cpp is in
[results/llamacpp/version.txt](results/llamacpp/version.txt).

One sequence (`llama-bench`, 5 repetitions), next to stage 1:

| runtime, weights | weights (GB) | prefill, 2,048 tokens (tok/s) | decode (tok/s) | time per token (ms) | memory bound (ms) | time / bound |
|---|---:|---:|---:|---:|---:|---:|
| transformers, FP16 | 3.09 | 19,750 | 39 | 25.7 | 3.0 | 8.6 |
| llama.cpp, F16 | 3.09 | 14,485 | 183 | 5.5 | 3.0 | 1.8 |
| llama.cpp, Q8_0 | 1.65 | 13,177 | 268 | 3.7 | 1.6 | 2.3 |
| llama.cpp, Q4_K_M | 0.99 | 11,633 | 326 | 3.1 | 0.96 | 3.2 |

Several sequences at once, decode throughput in tokens/s, context 128
(`llama-batched-bench`, one run):

| runtime, weights | batch 1 | batch 8 | batch 32 |
|---|---:|---:|---:|
| transformers, FP16 | 38 | 289 | 1,228 |
| llama.cpp, F16 | 172 | 1,188 | 2,629 |
| llama.cpp, Q8_0 | 252 | 1,288 | 2,521 |
| llama.cpp, Q4_K_M | 301 | 1,171 | 2,477 |

- **With the same FP16 weights, llama.cpp decodes 4.7 times faster at batch 1** (183
  against 39 tokens/s), at 1.8 times the memory bound instead of 8.6.
- **In llama.cpp, fewer bits per weight make decoding faster at batch 1**: 183, 268 and
  326 tokens/s. This is the direction a memory-bound step should take, though less than
  in proportion: 3.1 times fewer bytes make the step 1.8 times shorter. It is the
  opposite of what stage 3 measured in `transformers`.
- **The advantage shrinks with the batch size**: 4.1 times at batch 8, 2.1 times at batch
  32, and at batch 32 the three precisions are within 6% of each other.
- **`transformers` is faster in prefill, except on one short prompt**: 19,750 against
  14,485 tokens/s on one sequence of 2,048 tokens, 22,049 against 16,471 on 32 sequences
  of 1,024, but 4,418 against 6,332 on one sequence of 128. The passes are not the same:
  llama.cpp cuts a prompt into passes of 512 tokens (its default) where `transformers`
  does one pass. On a single pass of 512 tokens `transformers` is still ahead (16,271
  against 12,705).

The comparison has limits. The quantized formats are not the same as in stage 3
(GGUF `Q8_0` and `Q4_K_M` against bitsandbytes INT8 and NF4), and their quality was not
measured here. `llama-bench` measures decoding from an empty context; the batched tool,
with a 128-token prompt, gives 172 tokens/s for F16. Memory was read with `nvidia-smi`
over the whole run of each model (5.0, 3.6 and 2.9 GB for F16, Q8_0 and Q4_K_M, with a
34,000-token context allocated), which cannot be compared with the PyTorch figures.

### Stage 5: one hand-written kernel

```bash
python -m crosslayer.kernel
```

At batch 1, decoding is a chain of matrix-vector products, and the roofline model says
each is limited by the bytes of the matrix that must be read.
[crosslayer/kernel.py](crosslayer/kernel.py) tests that directly: a CUDA kernel, 20 lines
long, that multiplies a vector by a matrix stored as 8-bit integers, compared with
PyTorch on the same matrix in FP32 and FP16. Two versions of the kernel differ only in
how they read memory: one byte at a time, or four.

The largest matrix of the model, the output layer (151,936 × 1,536), average of 200
calls:

| method | bytes per weight | time (ms) | memory bound (ms) | time / bound |
|---|---:|---:|---:|---:|
| PyTorch, FP32 | 4 | 0.89 | 0.91 | 1.0 |
| PyTorch, FP16 | 2 | 0.70 | 0.45 | 1.6 |
| kernel, one byte per read | 1 | 0.41 | 0.23 | 1.8 |
| kernel, four bytes per read | 1 | 0.28 | 0.23 | 1.2 |

- **The time of a matrix-vector product falls with the bytes read, but not in
  proportion.** PyTorch in FP32 sits on the memory bound. In FP16, with half the bytes,
  it is only 1.3 times faster, at 1.6 times its own bound.
- **The int8 kernel is 2.5 times faster than PyTorch in FP16** on this matrix (0.28
  against 0.70 ms; 2.1 times in a second run), and 1.6 times on an MLP matrix of
  8,960 × 1,536 (0.020 against 0.033 ms). Halving the bytes explains at most a factor
  of 2; the rest comes from PyTorch's FP16 product being farther from its bound than the
  kernel is from its own.
- **How the kernel reads memory matters**: reading four weights per access instead of
  one makes the same arithmetic 1.3 to 1.4 times faster.

A second run gave 0.33 ms instead of 0.28 for the four-byte kernel on the output layer
([results/kernel_run2.txt](results/kernel_run2.txt)); the other rows moved by less than
9%. The kernel is an experiment on one operation: it was not put into the model, and the
quality of this simple per-row int8 rounding was not measured on the model.

## What the five stages say together

Where the time goes depends on the phase. **Prefill** is limited by the arithmetic of the
card: on large passes `transformers` reaches about 1.8 times the compute bound, and
nothing tried here did better. **Decode** is limited, on paper, by the bytes of the weights that each token
has to read. In `transformers` it is not: the card waits for the CPU two thirds of the
time, and the step is 8.6 times above the bound.

The layers interact, and the same choice can go in opposite directions:

- **Quantization × runtime.** For one sequence, storing the weights on fewer bits makes
  decoding 4.6 times slower in `transformers` with bitsandbytes INT8, and 1.5 to 1.8
  times faster in llama.cpp (at batch 32 its three precisions are within 6% of each
  other). This fits a choice that pays only where the runtime lets memory be the limit;
  that cause was not tested.
- **Quantization × kernel.** On the largest matrix, a kernel written for int8 weights is
  2.1 to 2.5 times faster (two runs) than PyTorch's FP16 product, on a card with no
  integer tensor cores.
- **Batch size × runtime.** Batching hides the overhead of `transformers`: at a context
  of 128, its disadvantage against llama.cpp falls from 4.5 times at batch 1 to 2.1
  times at batch 32.

Where the memory goes: the weights (3.09 GB in FP16; the measured peak with one short
sequence is 3.11 GB in FP16 and 1.26 GB in 4-bit) plus a part that grows with
batch × context, of which the KV cache takes 28,672 bytes per token and per sequence.
The measured peak reaches 15.5 GB for 32 sequences of 4,096 tokens.
