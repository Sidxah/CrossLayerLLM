| model                          |       size |     params | backend    | ngl |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --------------: | -------------------: |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CUDA       |  99 |           pp128 |     4615.62 ± 367.11 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CUDA       |  99 |           pp512 |     9296.53 ± 583.49 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CUDA       |  99 |          pp1024 |    10769.56 ± 731.34 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CUDA       |  99 |          pp2048 |    11633.09 ± 312.66 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CUDA       |  99 |          pp4096 |    11506.62 ± 170.27 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CUDA       |  99 |            tg64 |        325.61 ± 3.54 |

build: 918fe46 (1)
