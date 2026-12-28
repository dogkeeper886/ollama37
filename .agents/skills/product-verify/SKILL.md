---
name: product-verify
description: >-
  ollama37 serves models from a CUDA 11.4 build across sm37 (Tesla K80), sm61
  (Pascal, e.g. GTX 1080 Ti / P40), and sm86 (Ampere, e.g. RTX 3060) GPUs. An
  agent that needs the real product, to prove a change or reproduce a bug, runs
  what it finds in the repo: a unit test, a go build on the host or a command
  it guesses. The guess checks the code instead of what the target GPU serves,
  so the person runs ollama37 on real hardware to check every change. This
  skill tells any agent that needs the real ollama37 how to build, run and test
  it across target GPU architectures by the steps below.
---

Verify ollama37:
1. Build ollama37 by a route of the [`build-ollama37`](../build-ollama37/SKILL.md) skill: local in Docker (`ollama37-builder`, native `37-real..86-real`), local on the host, or the GitHub Action [`build.yml`](../../../.github/workflows/build.yml) (optionally pushing a candidate image to `CANDIDATE_REPO`).
2. On a systemd GPU host (`sm37` K80), run `dist/bin/ollama` under `systemctl --user start ollama`, or deploy an image with [`deploy.yml`](../../../.github/workflows/deploy.yml) (`-f runner_label=sm37`).
3. On a Kubernetes/k3s GPU host (`sm61`/`sm86`), deploy with [`deploy.yml`](../../../.github/workflows/deploy.yml) (`-f runner_label=<sm61|sm86> -f image=<ref> -f restart=true`), or yield that card's Deployment manually with a restore `trap` and run `dist/bin/ollama` pinned with `CUDA_VISIBLE_DEVICES=<gpu-uuid>`.
4. Test ollama37 with [`verify.yml`](../../../.github/workflows/verify.yml) (`-f runner_label=<sm37|sm61|sm86>`, `-f image=<ref>` for candidate tags; scope-graded `canary`, `pipeline.ts`, isolated K80 `launches`, and per-tier release diff summary) or [`release.yml`](../../../.github/workflows/release.yml) (`build` → per-tier `deploy` & `verify` → `promote`); for a local build, run `pipeline.ts` or the individual scripts from `cicd/tests/` by [Run it](../../../cicd/README.md#run-it) in `cicd/README.md`, and run mixed-GPU checks manually with `CUDA_VISIBLE_DEVICES=<uuid0>,<uuid1>` outside normal CI.
