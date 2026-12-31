# cicd

Before an image ships, CI answers one question: does this build still produce language on a K80? Two tests ask it, models and throughput, and every model reply they get goes through one call path that checks it and has the agent judge read it. A reply nobody read cannot pass, and "0 failed" means every reply was checked and judged (#542).

## Layers

| Layer | Tool | Holds |
|---|---|---|
| Shell | bash, `cicd/scripts/` | load per-card env on mixed-GPU hosts, build the image, deploy the container and health-check it, hand the GPU over and back, start and remove the judge's server, turn the GPU launch count on and off, the canary, the structure check |
| Library | TypeScript, `cicd/tests/lib/` | the only call to the model, the script check, the judge, the prompt loader, the run wrapper |
| Tests | four scripts, `cicd/tests/` | a prompt name or an eval case × a model list, nothing else |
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
  └─ report + exit      "N models, N replies, N judged, N abstained, N failed the check, K failed"
```

- `lib/ollama.ts` is the only code that talks to Ollama. `generate` (and `converse`, the same with a tool menu) is the only way a judged test gets model text, and it records into a run, which only `runTest` makes. `mcp-eval.ts` gets its rounds from `toolRounds` instead, and its eval cases grade them.
- `lib/check.ts`: the reply has text, is not a loop, holds what the prompt planted, and is not a refusal.
- `lib/judge.ts`: Claude Code on Ollama (`JUDGE_BASE_URL`, `JUDGE_MODEL`), in an empty working directory, one fresh session per question. The answer must open with yes or no; anything else is an abstain, and an abstain fails.
- The judge has its own server, so no build moves it (#597). `judge-up.sh` runs the digest-pinned `JUDGE_IMAGE` from the `cicd-1` GitHub environment as `ollama37-judge` on `:11435`, with the host's model store mounted read-only and pruning off, and fails unless `ornith-1.5:9b` is the pinned digest. The host's own server, a systemd unit or a bare binary, never judges, and it gets the GPU back after the last verdict.

## One file for every prompt and judge question

`cicd/tests/prompts.yaml` holds what the tests send and what the judge asks; the MCP eval's prompts are its cases' `prompt.md` files. A test names a prompt; the prompt names its judge question and the answer that passes. `cicd/scripts/check-structure.sh` fails a change that calls the model outside `lib/ollama.ts` or writes prompt text anywhere else. `OLLAMA37_PROMPTS=<file>` runs an experiment without a code change.

| Prompt | Test | Judge |
|---|---|---|
| `short-answer` | models | `broken`: "Is this text garbage, crash output, or words in random order?" (passes on no) |
| `image` (gemma4:12b, ornith-1.5:9b, ornith-1.5:35b, muse-glimmer-1.5), `audio` (gemma4:12b), `time-tool` (qwen3.8:27b, muse-glimmer-1.5) | models | `broken`, `grounded` |
| `speech-rewrite`, `farewell-summary` | throughput | `broken` |

## The MCP test as eval cases

`mcp-eval.ts` checks that the server carries a ported model's tool call through its whole path (#707). Its cases are in Claude Code's plugin eval schema 1.1 under `cicd/tests/evals/<case>/`: `case.yaml`, `prompt.md`, `graders/*.md`. It runs them itself, because `claude plugin eval` cannot call ollama37. The runner checks that TestLink answers before any model loads. It runs each case once per model on a fresh load, streamed, and saves the evidence the graders read to `results/mcp-eval/<model>/<case>/`: `show.json`, `rounds.json`, `tool_calls.json`, `stream.jsonl`, `grading.json`. No judge runs.

| Grader | Verify that … | Issue |
|---|---|---|
| 01 | a chat request is accepted with tools whose parameters have typed properties | #382 |
| 02 | the tools are rendered into the prompt with the model's own chat format | #366, #595 |
| 03 | generation is stopped at the tool call with the model's end-of-call token | #600 |
| 04 | the thinking block is closed with a turn that goes from thinking straight to a tool call on `/v1/messages` | #605 |
| 05 | only the new turn is prefilled with each round after a tool call, by the server's own count in its log | #555, #624 |
| 06 | the tool call is returned in `tool_calls` with no call text left in the content | |
| 07 | the thinking is kept out of the answer with a thinking model | #595 |
| 08 | the arguments are typed as the tool's schema declares with each tool call | |

`list-projects-chat` runs on `/api/chat` with graders 01–03 and 06–08, and `list-projects-messages` on `/v1/messages` with 01–04 and 06–08. `cache-reuse-messages` runs 01 and 05 on its own session: two calls with two arguments each, an answer, then a follow-up message that re-renders both calls (#555) and the earlier thinking (#624). The API counts the whole prompt, cached or not (#466), so the runner reads what each request prefilled from the server container's `completion` log lines (`docs/server-log-metrics.md`); without the container, 05 is not measured and fails. All three cases offer TestLink's 11 read-only tools so a model cannot mutate TestLink and prompts stay compact within the default 8,192-token window `/v1/messages` runs at.

## Run it

From `cicd/tests/` after `npm ci`:

```bash
npx tsx models.ts --models "gemma3:4b"                  # one model = an inference test
npx tsx throughput.ts --models "gemma3:4b" [--prompt farewell-summary]
npx tsx mcp-eval.ts --models "gemma4:26b"              # TestLink must answer; no judge
npx tsx launches.ts --models "gemma3:4b" [--update]       # needs ../scripts/launch-count.sh on; no judge
npx tsx pipeline.ts --scope core --checks infer,throughput [--dry-run]  # model-first, 1 load per model (#721)
npx tsx pipeline.ts --tag kernel:fwht --checks infer,throughput,throughput-8k  # RTS tag-scoped run
npx tsx report-ingest.ts --release v2.4.0 --dir results/                        # convert CI JSON -> cicd/reports/releases/ (#726)
npx tsx report-diff.ts v2.3.9-sm37 v2.4.0-sm37                                  # diff two releases
npx tsx report-render.ts --release v2.4.0-sm37 [--vs v2.3.9-sm37] [--model M]   # layered report or model trend
../scripts/canary.sh                                    # the judge still catches garbage
../scripts/check-structure.sh                           # the structure still holds
```

Each prints a markdown report and takes `--output <file>` for JSON. The judge needs Docker with the NVIDIA runtime, and the same environment the workflows set: `OLLAMA37_MODELS_DIR`, `JUDGE_IMAGE` (the pinned digest from the `cicd-1` environment), `JUDGE_BASE_URL=http://localhost:11435`, `JUDGE_MODEL=ornith-1.5:9b`.

In CI:

| Workflow | What it runs |
|---|---|
| `release.yml` (Release) | full release gate: `build` (with optional candidate push to `vars.CANDIDATE_REPO`) → `deploy` → `verify` on `sm37` (+ optional `sm61`/`sm86`) → release `.jsonld` reports → optional zero-rebuild digest `promote` to Docker Hub + `vars.MIRROR_REPO` (#729, #743) |
| `verify.yml` (Verify) | standalone & reusable scope-graded verification (`canary` → `pipeline.ts` → optional isolated K80 `launches` → `report-ingest` + `report-diff` summary) without rebuilding (#729) |
| `build.yml` (Build) | toolchain check; with `build_image`, compile via `compile-in-builder.sh` (script-managed out-of-source cache, `fleet` 3-arch or `release` 9-arch profile, auto `.stamp` invalidation), package with `Dockerfile.package`, retag, and optionally push `candidate_tag` to `vars.CANDIDATE_REPO` (#743, #757) |
| `deploy.yml` (Deploy) | GPU hand-over, optional candidate `image` pull, container up, health checks, GPU back (#743) |

## The host decides the server under test

Each runner's `.env` (in the runner's folder, e.g. `~/actions-runner/.env`; template: [`runner.env.example`](runner.env.example)) names its own. The runner reads it only at start, so restart its service after a change. On a mixed-GPU host carrying multiple card labels on one runner (e.g. `sm61` and `sm86`), keep shared host settings in `.env` and put per-card overrides in `${OLLAMA37_CARDS_DIR:-/etc/ollama37/cards}/${RUNNER_LABEL}.env` — `cicd/scripts/load-card-env.sh` (run by `.github/actions/identify-host`) exports that card's file into `$GITHUB_ENV` and fails closed if a cards directory is active but the card file is missing (#756). Single-tier hosts (`sm37`) without a cards directory skip it unchanged:

| Knob | Read by |
|---|---|
| `OLLAMA37_CARDS_DIR` (default `/etc/ollama37/cards`) | `load-card-env.sh` (via `identify-host`): directory of `<RUNNER_LABEL>.env` per-card overrides on single-runner mixed-GPU hosts; absent = no-op (#756) |
| `OLLAMA37_SERVICE`, `OLLAMA37_YIELD_SERVICE` | systemd GPU hand-over; unset = touch no systemd units |
| `OLLAMA37_YIELD_K8S_DEPLOY`, `OLLAMA37_YIELD_K8S_NS` | k3s GPU hand-over (`kubectl scale` one or more comma/space-separated Deployments to 0/1 in namespace, default `llm`, #743, #776) |
| `OLLAMA37_COMPOSE_MANAGED` (`1`) | `gpu-yield.sh` / `gpu-restore.sh`: start/stop the CI docker compose container even without k3s yield (#776) |
| `OLLAMA37_GPU_DEVICES` (default `all`), `OLLAMA37_JUDGE_GPU_DEVICES` | `judge-up.sh` and `docker-compose.ci.yml`: pin CI and judge containers via `NVIDIA_VISIBLE_DEVICES` to one or comma-separated GPU UUIDs, with optional judge-only fast-GPU override (#743, #776) |
| `OLLAMA37_PORT` (default `11434`), `OLLAMA37_JUDGE_PORT` (default `11435`), `OLLAMA37_JUDGE_CONTAINER` (default `ollama37-judge`), `OLLAMA37_JUDGE_CTX` (default `8192`) | per-card port/container isolation and judge context window (#743, #756, #804) |
| `OLLAMA37_CONTAINER` (default `ollama37`) | `deploy.sh`, `lib/gpu.ts`: VRAM attribution, the launch count, the prefill counts in its log |
| `OLLAMA37_BUILD_CACHE`, `OLLAMA37_BUILD_JOBS`, `OLLAMA37_BUILD_PROFILE`, `OLLAMA37_BUILD_CLEAN`, `OLLAMA37_BUILDER`, `OLLAMA37_CCACHE_REMOTE`, `OLLAMA37_CCACHE_MAXSIZE`, `OLLAMA37_NO_CCACHE` | `compile-in-builder.sh` / `build-image.sh`: host cache root (default `~/.cache/ollama37-build`), parallel compile jobs cap, arch profile (`fleet` `37;61;86` or `release` `37..86`), `--clean` override, builder image ref, and optional local + HTTP `bazel-remote` `ccache` across `main` and `ref/upstream-k80` (#757, #759) |
| `OLLAMA37_ROOT` (default: two levels above the script) | `build-image.sh`, `compile-in-builder.sh`, `deploy.sh`, `gpu-yield.sh`, `launch-count.sh`: the repo root that holds `docker/` |
| `OLLAMA37_LAUNCH_FILE` (default `/tmp/ollama37-launches`) | `launch-count.sh`, `launches.ts`: the file in the container that holds the launch count |
| `OLLAMA37_COMPOSE_FALLBACK` (`1`) | `gpu-yield.sh`: on a host with no `OLLAMA37_SERVICE`, start the container with docker compose |
| `OLLAMA37_DIE_MIB` (default 11441) | `models.ts`: one die's memory, for the VRAM check |
| `OLLAMA37_MODELS_DIR` | the model store the CI container and the judge mount |
| `OLLAMA_HOST` (default `http://localhost:11434`) | everything |
| `OLLAMA37_MODELS`, `OLLAMA37_THROUGHPUT_MODELS`, `OLLAMA37_MCP_MODELS` | optional host overrides when `--models` is not given; unset falls back to the active, `throughput`, and `mcp` sets in [`models.jsonld`](models.jsonld) (rules: [`model-selection.md`](model-selection.md)) |
| `OLLAMA37_CATALOG` | path to the Schema.org JSON-LD model catalog (default `cicd/models.jsonld`) |
| `OLLAMA37_MAX_VRAM_GIB` | optional runner VRAM ceiling in GiB used by long-context spill checks (e.g., `11` on GTX 1080 Ti, `22` on 2-die K80, `33` on mixed); catalog selection stays unified across all tiers |
| `MCP_COMMAND`, `MCP_ARGS`, `MCP_ENV` | the MCP server under test (default testlink-mcp) |
