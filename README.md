# CrossLayerLLM

**One question:** when a small LLM (1 to 3 billion parameters) is served on a single
NVIDIA Tesla V100, where do the time and the memory go, and how do the choices made at
each layer of the stack (model, runtime, GPU kernels) interact?

The project answers it by measurement, one layer at a time.

| Stage | What it does | Status |
|---|---|---|
| 1. Benchmark harness | time to first token, throughput and memory against batch size and context length | done, first table below |
| 2. Profiling and roofline | split prefill from decode, compare measured latency with what the hardware allows | not started |
| 3. Quantization | FP16, INT8 and 4-bit: perplexity against latency and memory | not started |
| 4. Runtimes | Hugging Face `transformers` against an inference engine | not started |
| 5. One GPU kernel | a hand-written kernel compared with PyTorch | not started |

## The hardware, and why it shapes everything

The card is a **Tesla V100S PCIe 32 GB** (*Volta* architecture, CUDA compute capability
7.0), in a university-hosted machine with an Intel Xeon Gold 6226R. Volta is old enough
that current software has started to drop it.

| Fact | Source | Consequence for this project |
|---|---|---|
| Tensor cores accelerate FP16 only: no BF16, no INT8 | NVIDIA documentation; `native bf16 False` measured on the card | models are loaded in FP16; quantization saves memory, not arithmetic |
| 1,134 GB/s memory bandwidth, 130 TFLOPS FP16 peak | NVIDIA datasheet, not measured yet | the two ceilings of the roofline model in stage 2 |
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
- **Some cells sit near 33 ms instead of 26 ms** (for example batch 1, context 1,024)
  with no pattern in batch or context. This is a single run; the cause is not known yet
  and the grid has to be repeated before reading anything into it.
