# cicd

Before an image ships, CI answers one question: does this build still produce language on a K80? Three tests ask it, and every model reply they get goes through one call path that checks it and has the agent judge read it. A reply nobody read cannot pass, and "0 failed" means every reply was checked and judged (#542).

## Layers

| Layer | Tool | Holds |
|---|---|---|
| Shell | bash, `cicd/scripts/` | build the image, deploy the container and health-check it, hand the GPU over and back, start and remove the judge's server, the canary, the structure check |
| Library | TypeScript, `cicd/tests/lib/` | the only call to the model, the script check, the judge, the prompt loader, the run wrapper |
| Tests | three scripts, `cicd/tests/` | a prompt name × a model list, nothing else |
| Workflow | GitHub Actions, `.github/workflows/` | wiring only |

`cicd/scripts/scrub-session-log.sh` isn't part of a run: it masks a Claude Code session log before it is kept in `.sessions/` (#532).

Setup is shell, not tests: it leaves a usable image and a healthy server, or fails the job, and adds nothing to a test count.

## Every reply is checked and judged

```
runTest('models', body)
  ├─ yield GPU          cicd/scripts/gpu-yield.sh
  ├─ body(run): generate(run, model, name) → reply → check → recorded
  ├─ start the judge    cicd/scripts/judge-up.sh
  ├─ judge every recorded reply
  ├─ remove the judge   cicd/scripts/judge-down.sh
  ├─ restore GPU        cicd/scripts/gpu-restore.sh
  └─ report + exit      "N models, N replies, N judged, K failed"
```

- `lib/ollama.ts` is the only code that talks to Ollama. `generate` (and `converse`, the same with a tool menu) is the only way to get model text, and it records into a run, which only `runTest` makes.
- `lib/check.ts`: the reply has text, is not a loop, holds what the prompt planted, and is not a refusal.
- `lib/judge.ts`: Claude Code on Ollama (`JUDGE_BASE_URL`, `JUDGE_MODEL`), in an empty working directory, one fresh session per question. The answer must open with yes or no; anything else is an abstain, and an abstain fails.
- The judge has its own server, so no build moves it (#597). `judge-up.sh` runs the digest-pinned `JUDGE_IMAGE` from the `cicd-1` GitHub environment as `ollama37-judge` on `:11435`, with the host's model store mounted read-only and pruning off, and fails unless `ornith-1.5:9b` is the pinned digest. The host's own server, a systemd unit or a bare binary, never judges, and it gets the GPU back after the last verdict.

## One file for every prompt and judge question

`cicd/tests/prompts.yaml` holds what the tests send and what the judge asks. A test names a prompt; the prompt names its judge question and the answer that passes. `cicd/scripts/check-structure.sh` fails a change that calls the model outside `lib/ollama.ts` or writes prompt text anywhere else. `OLLAMA37_PROMPTS=<file>` runs an experiment without a code change.

| Prompt | Test | Judge |
|---|---|---|
| `short-answer` | models | `broken`: "Is this text garbage, crash output, or words in random order?" (passes on no) |
| `image`, `audio` (gemma4:12b), `time-tool` (qwen3.8:27b) | models | `broken`, `grounded` |
| `speech-rewrite`, `farewell-summary` | throughput | `broken` |
| `tool-call` | mcp | `grounded`: "Does this answer use the result?" (passes on yes) |

## Run it

From `cicd/tests/` after `npm ci`:

```bash
npx tsx models.ts --models "gemma3:4b"                  # one model = an inference test
npx tsx throughput.ts --models "gemma3:4b" [--prompt farewell-summary]
npx tsx mcp.ts --models "qwen3.8:27b"
npx tsx launches.ts --models "gemma3:4b" [--update]       # needs ../scripts/launch-count.sh on; no judge
../scripts/canary.sh                                    # the judge still catches garbage
../scripts/check-structure.sh                           # the structure still holds
```

Each prints a markdown report and takes `--output <file>` for JSON. The judge needs Docker with the NVIDIA runtime, and the same environment the workflows set: `OLLAMA37_MODELS_DIR`, `JUDGE_BASE_URL=http://localhost:11435`, `JUDGE_MODEL=ornith-1.5:9b`.

In CI:

| Workflow | What it runs |
|---|---|
| `pipeline.yml` (Build + Test Pipeline) | build → deploy → canary → models, each only after the one before passed |
| `build.yml` (Build) | toolchain check; with `build_image`, compile, retag, and remove the build cache it wrote and the image it replaced |
| `deploy.yml` (Deploy) | GPU hand-over, container up, health checks, GPU back |
| `test-canary.yml` (Canary) | the judge still catches garbage |
| `test-models.yml` (Models) | every model; one model is an inference test |
| `test-launches.yml` (Launches) | GPU launches per decoded token against `launches.json`, on the K80 only |
| `test-throughput.yml`, `test-mcp.yml`, `test-launches.yml` | run on their own, outside the pipeline |

## The host decides the server under test

Each runner's `.env` (in the runner's folder, e.g. `~/actions-runner/.env`; template: [`runner.env.example`](runner.env.example)) names its own. The runner reads it only at start, so restart its service after a change:

| Knob | Read by |
|---|---|
| `OLLAMA37_SERVICE`, `OLLAMA37_YIELD_SERVICE` | the GPU hand-over; unset = test whatever serves `OLLAMA_HOST` |
| `OLLAMA37_CONTAINER` (default `ollama37`) | `deploy.sh`, VRAM attribution |
| `OLLAMA37_ROOT` (default: two levels above the script) | `deploy.sh`, `gpu-yield.sh`: the repo root that holds `docker/` |
| `OLLAMA37_COMPOSE_FALLBACK` (`1`) | `gpu-yield.sh`: on a host with no `OLLAMA37_SERVICE`, start the container with docker compose |
| `OLLAMA37_DIE_MIB` (default 11441) | `models.ts`: one die's memory, for the VRAM check |
| `OLLAMA37_MODELS_DIR` | the model store the CI container and the judge mount |
| `OLLAMA_HOST` (default `http://localhost:11434`) | everything |
| `OLLAMA37_MODELS`, `OLLAMA37_THROUGHPUT_MODELS`, `OLLAMA37_MCP_MODELS` | the model list when `--models` is not given |
| `MCP_COMMAND`, `MCP_ARGS`, `MCP_ENV` | the MCP server under test (default testlink-mcp) |
