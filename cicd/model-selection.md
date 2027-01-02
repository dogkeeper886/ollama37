# Selecting and retiring models under test

Every model ported to `ollama37` adds disk space and CI run time. Rather than growing flat lists until disk and runtime exhaust the runner, each model enters, runs in, and leaves CI by objective rules drawn from standard QA test design (ISTQB and NIST).

## 1. Match each model to a check's objective

| Check | Objective | Selection rule |
| :--- | :--- | :--- |
| `models` | Verify every supported code path loads, uses the K80 GPU, and outputs valid language (plus vision, audio, or tool use where supported). | Minimum covering set: smallest model per unique code-path partition. |
| `launches` | Catch edits that disable a K80 fused kernel or add GPU launches per decoded token. | One representative per distinct custom K80 kernel/fusion path. |
| `throughput` | Track prefill and decode speed on workloads that matter (short and 8k context). | Small fixed set of `core` daily drivers plus key boundary shapes (dense/MoE, 1-die/multi-die). |
| `mcp-eval` | Verify end-to-end tool rendering, stop tokens, thinking blocks, typed arguments, and KV cache reuse. | One small, fast model per native renderer/parser family. |

When **porting a new model**, run all applicable checks once to prove the port and capture baseline metrics (`launches`, short/8k `throughput`, tool behavior). In **recurring CI**, run only the checks each model owns above so slow stages (`throughput`, `mcp-eval`) stay bounded.

## 2. Five selection and retirement rules

1. **Equivalence Partitioning + Boundary Value Analysis (EP / BVA):** Group models that execute the same `(engine, architecture, FFN type, quantization, renderer/parser, modality)` tuple into one partition, and keep the **smallest** model in the family that represents it — checking available upstream sizes, not only tags already on disk. Add a larger sibling only where it crosses a boundary or enters an untested code branch: 1-die fit (`<10 GiB`), multi-die split (`>11 GiB`, enabling `#617` prefill overlap), MoE / routed-value paths (e.g., `k2-horizon` MoE/MoVA), or CPU-pinned host weights (e.g., PLE tables).
2. **Pairwise / Combinatorial Coverage:** Ensure key two-way interactions (such as `MoE × multi-die`, `DeltaNet × long-context`, `SWA × vision`, `Q2_0 × DeltaNet`) are covered by at least one active model without testing the full Cartesian product.
3. **Risk-Based Tiering:**
   - **`core`** — daily-driver models and the pinned CI judge (`cicd/README.md`). Protected from retirement; run the full suite including `throughput`.
   - **`coverage`** — smallest model that owns at least one uncovered partition, pairwise interaction, parser family, modality, or custom K80 kernel (`ml/backend/ggml/README.md`). Runs functional, placement, and `launches` (plus `mcp-eval` when it owns a parser); skips heavy `throughput` unless it is the sole representative of a performance-critical shape.
4. **Regression Test Selection (RTS):** Grade CI scope by what changed instead of running the full list for narrow edits:
   - *Parser / renderer / tool-call edit:* 1 small model per affected parser (`infer` + `mcp-eval` / `time-tool`).
   - *Single architecture or single K80 kernel edit:* models exercising that architecture or kernel (`infer` + `launches` + `throughput`).
   - *Shared CUDA, ggml, or scheduler edit:* all `core` + `coverage` models (`infer` + `placement` + `launches`, plus `throughput` on `core`).
   - *Release / pipeline:* full active `core` + `coverage` matrix.
5. **Test Suite Minimization & Retirement:** Retire a model when **every** partition, pairwise interaction, parser, modality, and K80 kernel it covers is already covered by smaller or newer active models, **and** it is neither `core` nor the pinned CI judge. Remove retired models from the active model list (or catalog) and `cicd/tests/launches.json`, then reclaim disk space with `ollama rm`.

## 3. Unified single-catalog & post-run placement classification

Maintain **one active model catalog** in [`models.jsonld`](models.jsonld) rather than separate per-tier or per-VRAM model lists. All architecture tiers (`sm37` primary, plus optional `sm61`, `sm86`, `sm61-sm86`, and legacy `sm37-2die` / `sm37-sm61`) run the same unified catalog without upfront VRAM exclusion:

1. **No static VRAM exclusion:** `selectModels()` does not drop models based on `OLLAMA37_MAX_VRAM_GIB`; `OLLAMA37_MAX_VRAM_GIB` only marks models whose `memoryRequirements` exceed the card's VRAM ceiling as eligible for expected long-context spill (`gpu > 0`).
2. **Post-run placement telemetry:** After each model loads, `stages.ts` reads live `/api/ps` (`gpuPct`), `nvidia-smi` (`vramMib`, `dies`), and the server's commit/offload log (`layers`, `host_expert_layers`) and tags the result:
   - **`vram-fit`:** All transformer layers and routed experts reside on GPU (`host_expert_layers == 0`, distinguishing host-pinned vision/audio encoders and PLE/n-gram tables from real spill; falls back to `gpuPct == 100%` without container logs). `fits()` still checks that no extra GPU die is wasted.
   - **`sysram-offload`:** Transformer layers or routed experts spilled to host RAM (`gpuPct > 0` still catches accidental full-CPU `0%` fallback).
3. **Placement-aware release diffs:** Schema.org release reports and `report-diff.ts` record `placement` and `gpuPct` alongside throughput so any unexpected shift (`vram-fit` → `sysram-offload` or a `gpuPct` drop) is flagged as a regression.

## 4. Derive facts from code and `/api/show`

Never assume a model's engine, architecture, quantization, parser, or modality from its tag name (for example, `deepseek-r1:1.5b` uses `qwen2` on the llama.cpp path while `deepseek-r1:8b` uses `qwen3` on the Go engine). Always inspect `fs/ggml/ggml.go` (`OllamaEngineRequired`), `model/parsers/parsers.go`, `ml/backend/ggml/README.md`, and live `/api/show` metadata when auditing the matrix.

To run an audit or select models for a change, use the [`test-model-select`](../.agents/skills/test-model-select/SKILL.md) skill.
