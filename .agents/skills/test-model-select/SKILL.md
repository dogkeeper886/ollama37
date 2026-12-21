---
name: test-model-select
description: >-
  ollama37 tests ported models on the Tesla K80 across inference, launches,
  throughput and tool-calling suites. Every new model port adds disk usage and
  CI run time, and flat runner lists accumulate duplicate models while leaving
  newly ported code paths untested. Without a repeatable selection pass, an
  agent guesses which models to run, add or retire. This skill asks the agent
  to select, audit and retire test models by the steps below.
---

Select models under test:
1. Read `cicd/model-selection.md`, the active CI model lists (runner `.env`, `cicd/tests/launches.json`, `cicd/tests/prompts.yaml`, or the model catalog once present), `ml/backend/ggml/README.md`, `model/parsers/parsers.go` and `fs/ggml/ggml.go` (`OllamaEngineRequired`).
2. Query `/api/tags` and `/api/show` on the local Ollama server to collect each installed model's size, engine, architecture, FFN type, quantization, renderer, parser, modalities and GPU die count.
3. Map every installed and CI-listed model onto its equivalence partitions and key pairwise interactions.
4. Mark `core` models (daily drivers and the pinned CI judge in `cicd/README.md`) as protected from retirement.
5. Flag every supported architecture, code branch (such as dense vs MoE/MoVA), quantization, parser family, modality or custom K80 kernel with zero CI coverage, and pick the smallest model in that family (installed or available upstream) as an add candidate.
6. Flag every non-`core` model whose partitions, pairs, parsers, modalities and K80 kernels are fully covered by smaller or newer active models — or by a smaller upstream sibling in the same family — as a retire or swap candidate, with reclaimable disk GiB.
7. When scoping a change, map a newly ported model to all applicable stages once, or map a git diff's touched paths to the smallest covering subset of models and stages.
8. Present the proposed keep, add, run and retire table with each model's unique coverage or covering replacement, and wait for the user's confirmation before editing any list or running `ollama rm`.
