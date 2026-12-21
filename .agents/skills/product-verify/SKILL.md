---
name: product-verify
description: >-
  ollama37 serves models on the Tesla K80 from a CUDA 11.4 build. An agent
  that needs the real product, to prove a change or reproduce a bug, runs what
  it finds in the repo: a unit test, a go build on the host or a command it
  guesses. The guess checks the code instead of what the K80 serves, so the
  person runs ollama37 on the K80 to check every change. This skill tells any
  agent that needs the real ollama37 how to build, run and test it by the
  steps below.
---

Verify ollama37:
1. Build ollama37 by a route of the [`build-ollama37`](../build-ollama37/SKILL.md) skill: local in Docker, local on the host or the GitHub Action, which runs [`build.yml`](../../../.github/workflows/build.yml).
2. Run ollama37: a local build's `dist/bin/ollama` under the systemd user unit `ollama`, with `systemctl --user start ollama` as in [`build-ollama37`](../build-ollama37/SKILL.md), or the image `dogkeeper886/ollama37:latest` with [`deploy.yml`](../../../.github/workflows/deploy.yml).
3. Test ollama37 with [`verify.yml`](../../../.github/workflows/verify.yml) (scope-graded `canary`, `pipeline.ts`, isolated K80 `launches`, and release diff summary), [`release.yml`](../../../.github/workflows/release.yml) (`build` → `deploy` → full-set `verify`), or the legacy single-suite workflows (`test-canary.yml`, `test-launches.yml`, `test-mcp-eval.yml`, `test-models.yml`, `test-throughput.yml`); for a local build, run `pipeline.ts` or the individual scripts from `cicd/tests/` by [Run it](../../../cicd/README.md#run-it) in `cicd/README.md`.
