# Test Report — v2.3.9 (sm37)

**FAIL** · 17 passed · 8 failed

commit `77269399` · date `2026-12-22` · runner `sm37` · gpu `4x Tesla K80` · cuda `11.4` · vramPerDieMib `11441 MiB` · judge `ornith-1.5:9b` · canary `pass`

## Exceptions

| Model | Status | Detail |
| :--- | :---: | :--- |
| `bonsai-2:9b` | **FAIL** | 8k throughput failed; mcp 15/21 |
| `flint-1.1` | **FAIL** | 8k throughput failed |
| `lfm2.5-thinking:1.2b` | **FAIL** | mcp 20/21 |
| `lfm2.5:8b` | **FAIL** | mcp 20/21 |
| `llama3.1:8b` | **FAIL** | mcp 19/21 |
| `ministral-3:3b` | **FAIL** | mcp 19/21 |
| `qwen3-vl:2b` | **FAIL** | mcp 20/21 |
| `qwen3.5:9b` | **FAIL** | mcp 20/21 |

## Core Models

| Model | Infer | Launches/tok | Short P / D (tok/s) | 8k P / D (tok/s) | MCP |
| :--- | :---: | ---: | :---: | :---: | :---: |
| `ornith-1.5:9b` | PASS (img) | 860 | 133.95 / 19.01 | 131.48 / 17.96 | 21/21 |
| `qwen3.8:27b` | PASS (tool) | 1717 | 47.58 / 7.03 | 57.63 / 6.48 | 21/21 |
| `qwen4:35b-a3b-q4_K_M` | PASS | 1990 | 189.7 / 24.41 | 235.4 / 17.95 | 21/21 |

<details><summary>Coverage & other models (22)</summary>

| Model | Infer | Launches/tok | Short P / D (tok/s) | 8k P / D (tok/s) | MCP |
| :--- | :---: | ---: | :---: | :---: | :---: |
| `bonsai-2:9b` | PASS | 1014 | 126.14 / 24.69 | 123.86 / 22.89 | **15/21** |
| `deepseek-r1:1.5b` | PASS | 648 | 629.76 / 65.65 | 522.39 / 48.49 | — |
| `deepseek-r1:8b` | PASS | 796 | 124.31 / 19.62 | 105.39 / 16.49 | — |
| `flint-1.1` | PASS | 1432 | 214.44 / 35.31 | 327.83 / 31.41 | 21/21 |
| `gemma3:270m` | PASS | 420 | 4218.12 / 161.04 | 3859.27 / 154.39 | — |
| `gemma3:4b` | PASS | 788 | 256.91 / 32.31 | 254.81 / 30.75 | — |
| `gemma3n:e2b` | PASS | 1736 | 339.39 / 37.72 | 334.96 / 36.1 | — |
| `gemma4:12b` | PASS (img, aud) | 1206 | 79.91 / 12.21 | 77.89 / 10.68 | 21/21 |
| `gemma4:26b` | PASS | 1205 | 206.32 / 25.63 | 317.88 / 23.34 | 21/21 |
| `gemma4:e2b` | PASS | 856 | 1278.25 / 45.72 | 1169.11 / 41.5 | 21/21 |
| `gpt-oss:20b` | PASS | 773 | 210.38 / 23.35 | 187.21 / 22 | 21/21 |
| `ifm/k2-horizon:7b` | PASS | 797 | 124.75 / 18.93 | 106.96 / 15.99 | 21/21 |
| `inkling-2-mini` | PASS | 2581 | 85.6 / 11.64 | 64.2 / 10.44 | 21/21 |
| `lfm2.5-thinking:1.2b` | PASS | 296 | 792.54 / 116.21 | 742.52 / 102.73 | **20/21** |
| `lfm2.5:8b` | PASS | 506 | 435.09 / 77.1 | 417.15 / 70.71 | **20/21** |
| `llama3.1:8b` | PASS | 644 | 127.21 / 21.31 | 113.43 / 17.92 | **19/21** |
| `ministral-3:3b` | PASS | 551 | 433.01 / 39.7 | 207.57 / 31.5 | **19/21** |
| `muse-glimmer:30b` | PASS (img, tool) | 1285 | 50.21 / 6.65 | 63.61 / 6.33 | 21/21 |
| `ornith-1.5:35b` | PASS (img) | 1555 | 233.36 / 32.98 | 378.87 / 29.52 | 21/21 |
| `qwen3-vl:2b` | PASS | 621 | 519.83 / 66.18 | 387.35 / 47.37 | **20/21** |
| `qwen3-vl:30b` | PASS | 1206 | 225.41 / 33.98 | 201.71 / 24.78 | 21/21 |
| `qwen3.5:9b` | PASS | 860 | 131.84 / 19.23 | 130.26 / 18.31 | **20/21** |

</details>
