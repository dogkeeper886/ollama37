# Test Report — v2.4.0 (sm37)

**FAIL** · 21 passed · 4 failed · 1 regressed · 1 new · 1 retired

commit `40a4094` · date `2026-12-29` · runner `sm37` · gpu `4x Tesla K80` · cuda `11.4` · vramPerDieMib `11441 MiB` · judge `ornith-1.5:9b` · canary `pass`

## Exceptions

| Model | Status | Detail |
| :--- | :---: | :--- |
| `gemma4:26b` | **FAIL** | infer failed (dies: 20568 MiB across 4 die(s)) |
| `llama3.1:8b` | **FAIL** | mcp 19/21 |
| `ministral-3:3b` | **FAIL** | mcp 19/21 |
| `qwen3-vl:2b` | **FAIL** | mcp 20/21 |
| `ornith-1.5:35b` | **REGRESSED** | short prefill -5.8% |

## Changes vs `v2.3.9-sm37`

| Model | Status | Infer | Launches/tok | Short P / D (tok/s) | 8k P / D (tok/s) | MCP |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: |
| `bonsai-2:9b` | IMPROVED | PASS | 639 (-375) | 125.92 (-0.2%) / 25.06 (+1.5%) | — | — |
| `deepseek-r1:1.5b` | IMPROVED | PASS | 453 (-195) | — | — | — |
| `deepseek-r1:8b` | IMPROVED | PASS | 620 (-176) | — | — | — |
| `flint-1.1` | IMPROVED | PASS | 1140.1 (-291.9) | — | — | 21/21 |
| `gemma3:270m` | IMPROVED | PASS | 366 (-54) | — | — | — |
| `gemma3:4b` | IMPROVED | PASS | 686 (-102) | — | — | — |
| `gemma3n:e2b` | IMPROVED | PASS | 1666 (-70) | — | — | — |
| `gemma4:12b` | IMPROVED | PASS (img, aud) | 1110 (-96) | 79.06 (-1.1%) / 12.02 (-1.6%) | — | — |
| `gemma4:26b` | **FAIL** | **FAIL** | 1083 (-122) | 176.71 (**-14.4%**) / 24.97 (-2.6%) | — | — |
| `gemma4:e2b` | IMPROVED | PASS | 749 (-107) | — | — | 21/21 |
| `gpt-oss:20b` | IMPROVED | PASS | 635.5 (-137.5) | — | — | — |
| `ifm/k2-horizon:7b` | IMPROVED | PASS | 618 (-179) | — | — | 21/21 |
| `inkling-2-mini` | IMPROVED | PASS | 2531 (-50) | — | — | 21/21 |
| `lfm2.5-thinking:1.2b` | IMPROVED | PASS | 264 (-32) | — | — | 20/21 → 21/21 |
| `lfm2.5:8b` | IMPROVED | PASS | 458 (-48) | — | — | — |
| `llama3.1:8b` | **FAIL** | PASS | 517 (-127) | 127.74 (+0.4%) / 20.53 (-3.7%) | — | **19/21** |
| `ministral-3:3b` | **FAIL** | PASS | 425 (-126) | — | — | **19/21** |
| `muse-glimmer-1.5` | NEW | PASS (img, tool) | 1074 | — | — | 21/21 |
| `muse-glimmer:30b` | RETIRED | — | — | — | — | — |
| `ornith-1.5:35b` | **REGRESSED** | PASS (img) | 967 (-588) | 219.81 (**-5.8%**) / 34.55 (+4.8%) | — | — |
| `ornith-1.5:9b` | IMPROVED | PASS (img) | 485 (-375) | 133.45 (-0.4%) / 18.75 (-1.4%) | 129.06 (-1.8%) / 17.67 (-1.6%) | 21/21 |
| `qwen3-vl:2b` | **FAIL** | PASS | 485 (-136) | — | — | **20/21** |
| `qwen3-vl:30b` | IMPROVED | PASS | 1017 (-189) | — | — | — |
| `qwen3.5:9b` | IMPROVED | PASS | 485 (-375) | — | — | — |
| `qwen3.8:27b` | IMPROVED | PASS (tool) | 966 (-751) | 47.66 (+0.2%) / 7.03 (0%) | 63.61 (+10.4%) / 6.45 (-0.5%) | 21/21 |
| `qwen4:35b-a3b-q4_K_M` | IMPROVED | PASS | 1270 (-720) | 185.91 (-2%) / 23.75 (-2.7%) | 302.14 (+28.4%) / 21.32 (+18.8%) | 21/21 |

### Retired from this release

- `muse-glimmer:30b`: Retired: superseded by muse-glimmer-1.5 (muse-glimmer arch, glimmer-1.5 renderer, PatchEmbedding1 split vision, faster and lower VRAM).

## Core Models

| Model | Infer | Launches/tok | Short P / D (tok/s) | 8k P / D (tok/s) | MCP |
| :--- | :---: | ---: | :---: | :---: | :---: |
| `ornith-1.5:9b` | PASS (img) | 485 | 133.45 / 18.75 | 129.06 / 17.67 | 21/21 |
| `qwen3.8:27b` | PASS (tool) | 966 | 47.66 / 7.03 | 63.61 / 6.45 | 21/21 |
| `qwen4:35b-a3b-q4_K_M` | PASS | 1270 | 185.91 / 23.75 | 302.14 / 21.32 | 21/21 |

<details><summary>Coverage & other models (22)</summary>

| Model | Infer | Launches/tok | Short P / D (tok/s) | 8k P / D (tok/s) | MCP |
| :--- | :---: | ---: | :---: | :---: | :---: |
| `bonsai-2:9b` | PASS | 639 | 125.92 / 25.06 | — | — |
| `deepseek-r1:1.5b` | PASS | 453 | — | — | — |
| `deepseek-r1:8b` | PASS | 620 | — | — | — |
| `flint-1.1` | PASS | 1140.1 | — | — | 21/21 |
| `gemma3:270m` | PASS | 366 | — | — | — |
| `gemma3:4b` | PASS | 686 | — | — | — |
| `gemma3n:e2b` | PASS | 1666 | — | — | — |
| `gemma4:12b` | PASS (img, aud) | 1110 | 79.06 / 12.02 | — | — |
| `gemma4:26b` | **FAIL** | 1083 | 176.71 / 24.97 | — | — |
| `gemma4:e2b` | PASS | 749 | — | — | 21/21 |
| `gpt-oss:20b` | PASS | 635.5 | — | — | — |
| `ifm/k2-horizon:7b` | PASS | 618 | — | — | 21/21 |
| `inkling-2-mini` | PASS | 2531 | — | — | 21/21 |
| `lfm2.5-thinking:1.2b` | PASS | 264 | — | — | 21/21 |
| `lfm2.5:8b` | PASS | 458 | — | — | — |
| `llama3.1:8b` | PASS | 517 | 127.74 / 20.53 | — | **19/21** |
| `ministral-3:3b` | PASS | 425 | — | — | **19/21** |
| `muse-glimmer-1.5` | PASS (img, tool) | 1074 | — | — | 21/21 |
| `ornith-1.5:35b` | PASS (img) | 967 | 219.81 / 34.55 | — | — |
| `qwen3-vl:2b` | PASS | 485 | — | — | **20/21** |
| `qwen3-vl:30b` | PASS | 1017 | — | — | — |
| `qwen3.5:9b` | PASS | 485 | — | — | — |

</details>
