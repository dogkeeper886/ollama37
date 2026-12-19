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
3. Test ollama37 with any of its test workflows: [`test-canary.yml`](../../../.github/workflows/test-canary.yml), whether the judge calls word salad garbage and passes a sound sentence on the `short-answer` prompt; [`test-launches.yml`](../../../.github/workflows/test-launches.yml), whether each model's GPU launches per decoded token stay within `cicd/tests/launches.json` on the K80, for a change to model code or kernels; [`test-mcp-eval.yml`](../../../.github/workflows/test-mcp-eval.yml), whether the server carries each model's tool calls through every step to a real MCP server; [`test-models.yml`](../../../.github/workflows/test-models.yml), whether each model loads, answers in language and uses the GPU; [`test-throughput.yml`](../../../.github/workflows/test-throughput.yml), each model's prefill and decode speed; or, for a local build, with the test scripts from `cicd/tests/` by [Run it](../../../cicd/README.md#run-it) in `cicd/README.md`.
