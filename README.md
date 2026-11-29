# CrossLayerLLM

**One question:** when a small LLM (1 to 3 billion parameters) is served on a single
NVIDIA Tesla V100, where do the time and the memory go, and how do the choices made at
each layer of the stack (model, runtime, GPU kernels) interact?

The project answers it by measurement, one layer at a time.

A course in French that explains the prerequisites and every stage from scratch is in
[docs/cours](docs/cours) (LaTeX, `pdflatex cours.tex`).

| Stage | What it does | Status |
|---|---|---|
| 1. Benchmark harness | time to first token, throughput and memory against batch size and context length | done, first table below |
| 2. Profiling and roofline | split prefill from decode, compare measured latency with what the hardware allows | done, profiler table to be re-measured |
| 3. Quantization | FP16, INT8 and 4-bit: perplexity against latency and memory | perplexity and memory done, timings pending |
| 4. Runtimes | Hugging Face `transformers` against an inference engine | script written ([scripts/llamacpp.sh](scripts/llamacpp.sh)), not run to the end |
| 5. One GPU kernel | a hand-written kernel compared with PyTorch | kernel written ([crosslayer/kernel.py](crosslayer/kernel.py)), not run on the GPU yet |

## The hardware, and why it shapes everything

The card is a **Tesla V100S PCIe 32 GB** (*Volta* architecture, CUDA compute capability
7.0), in a university-hosted machine with an Intel Xeon Gold 6226R. Volta is old enough
that current software has started to drop it.

| Fact | Source | Consequence for this project |
|---|---|---|
| Tensor cores accelerate FP16 only: no BF16, no INT8 | NVIDIA documentation; `native bf16 False` measured on the card | models are loaded in FP16; quantized weights get no help from the tensor cores |
| 1,134 GB/s memory bandwidth, 130 TFLOPS FP16 peak | NVIDIA datasheet; PyTorch reaches 1,031 GB/s and 102.7 TFLOP/s on the card | the two ceilings of the roofline model in stage 2 |
| CUDA 13 removed Volta; PyTorch 2.14.1 built for CUDA 12.6 is the last official wheel with V100 kernels | PyTorch release notes; this wheel runs on the card | PyTorch is pinned and installed from a specific index |
| vLLM dropped the card from 0.20 on, SGLang requires newer GPUs | their documentation, not tried here | llama.cpp is the planned engine for stage 4 |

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
python -m crosslayer.bench --model Qwen/Qwen2.5-1.5B-Instruct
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
| 1 | 128 | prefill | 34.5 | 17.7 | 51% | 1,396 |
| 32 | 1024 | prefill | 1,484 | 1,488 | 100% | 1,226 |
| 1 | 128 | decode | 31.9 | 7.4 | 23% | 1,339 |
| 32 | 128 | decode | 39.3 | 12.3 | 31% | 1,311 |
| 1 | 4096 | decode | 38.1 | 14.7 | 39% | 1,339 |
| 32 | 4096 | decode | 41.1 | 41.7 | 100% | 1,311 |

What the two tables show:

- **Prefill is compute-bound, as the model says.** Once a pass holds 4,096 tokens or
  more, the measured time is 1.7 to 1.9 times the compute bound, and the GPU works for the
  whole pass.
- **Decode is memory-bound on paper, and overhead-bound in this runtime.** At batch 1 the
  step has to read 3.09 GB of weights, which the card can do in 3.0 ms. It takes 26 ms.
  The profiler shows where it goes: at a context of 128 the GPU works about 7.4 ms per
  step and waits the rest of the time, while the CPU prepares and launches about 1,340
  small kernels one after the other (about 14 microseconds of waiting per kernel). The
  number of kernels does not depend on the batch size, which fits the constant step
  time of stage 1.
- **Even the time the GPU does work, 7.4 ms, is 2.5 times the memory bound.** What that
  gap is made of has not been measured.
- **At batch 32 and a context of 4,096 the GPU works for the whole step** (41 ms), so
  that cell is no longer limited by the CPU. The bound there is 6.7 ms.

Limits of these numbers. The profiler table was measured with a first version of the
script, which obtained the decode GPU time as the difference between two profiled runs;
the script now reads it from a single run and the table has to be measured again. Wall
times in that table come from 16 decode steps and are higher (30 to 41 ms) than the 26 ms
of stage 1; the GPU working times are the part to rely on.

### Stage 3: quantization

```bash
python -m crosslayer.perplexity                    # FP16
python -m crosslayer.perplexity --quantize int8
python -m crosslayer.perplexity --quantize 4bit
python -m crosslayer.bench --quantize 4bit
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

Latency of the quantized models: not available yet. The FP16 reference on the reduced
grid is in [results/quant_fp16.md](results/quant_fp16.md); the INT8 and 4-bit runs were
started on the card but their results have not been retrieved.
