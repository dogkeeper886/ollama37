# #705 — Produce several tokens per pass

ollama37 already has the core of this idea: Gemma 4's MTP drafter proposes tokens and one
batched forward checks them ([mtp-drafting.md](../mtp-drafting.md), #461). One draft per step
decodes 15 % faster on `gemma4:31b`; two or three drafts are slower. Strata's study points at
three gaps that keep the gain small: each draft costs a host round trip, the check grows too fast
with the number of tokens, and DeltaNet models cannot draft at all. All three fit in ollama37.

## What ollama37 does today

- **Drafter.** Only Gemma 4 has drafter code, and drafting runs only with `OLLAMA_DRAFTS` > 0 and a
  model file that carries `draft.*` tensors (`docs/mtp-drafting.md:11-17`,
  `model/models/gemma4/model_draft.go:29-33,85-87`). No library model ships one.
- **Draft loop.** `draft()` runs one drafter forward per draft, copies the full 262,144-word
  logits row and the hidden state to the host, and takes the argmax in a Go loop
  (`runner/ollamarunner/runner.go:1084-1104`).
- **Check.** The next batch is `[next, d1..dk]` in one forward; `specDecode` keeps a draft while
  the sampler's pick equals it (`runner/ollamarunner/runner.go:1006-1078`). At temperature 0 that is greedy; above 0
  it matches speculative sampling in distribution, because the drafter's pick is greedy.
- **Rollback.** Rejected drafts' cells leave the KV cache (`runner/ollamarunner/runner.go:1033-1039`,
  `kvcache/causal.go:1044-1096`). Recurrent models are refused, because only the KV cache rolls
  back (`docs/mtp-drafting.md:76-82`).
- **Bit-exact check.** The 2–4-token K80 kernels run each column with the batch-1 arithmetic, for
  q4_K and q6_K weights (`ml/backend/ggml/ggml/src/ggml-cuda/mmvq-k80.cu:682-686,941-949`), and
  attention runs the 1-token kernel per token for 2–4 query tokens (`ggml-cuda.cu:2378-2405`).
  Other weight types and more than 4 tokens use ggml's generic path.
- **CUDA graphs.** A batch of more than 1 token is never captured (`ggml-cuda.cu:3134-3140`), so
  the check step and, by inference, the draft steps run without graphs.
- **Measured** (`docs/mtp-drafting.md:44-56`, `gemma4:31b`, three dies, sampled Claude Code
  sessions):

  | Drafts per step | Decode tok/s | Accepted |
  |---|---:|---:|
  | 0 | 5.00 | – |
  | 1 | 5.75 | 76 % |
  | 2 | 4.72 | 65 % |
  | 3 | 4.44 | 55 % |

  A check step of 2, 3 and 4 tokens costs 1.34–1.40×, 2.07–2.15× and 2.54–2.67× a 1-token step
  (commit `60e8947e`).

**Inference from those numbers.** One draft at 76 % gives 1.76 tokens per step at a cost of
1.34–1.40×, which predicts 1.26–1.31× the speed; the sessions measured 1.15×. The gap puts the
draft itself — the drafter forward, the 1 MB logits copy and the Go argmax — at about 13–19 % of a
1-token step. The two measurements came from different runs, so this needs a direct measurement.

## Verdict per row

| Strata row | ollama37 today | Verdict | Why, and what a port needs |
|---|---|---|---|
| `Mtp`: the model's MTP layer drafts up to 3 tokens | Gemma 4 only, a fixed number of drafts | **in ollama37** (Gemma 4); **ollama37** for DeltaNet models | Strata drafts on Qwen DeltaNet models because its check leaves the recurrent state alone and its commit replays the accepted tokens from stored inputs (`include/strata/core/verify.hpp`, the STATE paragraph). ollama37 refuses recurrent models for lack of that rollback. Porting the replay into `kvcache/recurrent_checkpoints.go`'s path would let `ornith-1.5:35b` and `qwen3.6:35b` draft, if their files carry MTP tensors (#489 stopped allocating qwen35's) |
| Verify window: T tokens in one pass, bit for bit greedy | One batched forward; bit-exact for q4_K and q6_K at 2–4 tokens | **in ollama37**; the cost growth is **ollama37** work | Strata's window costs the dense weights read once. ollama37's 3-token step costs 2.1×, not near 1×, so the second draft cannot pay at 65 % acceptance. A per-op profile of the 3-token step would show what grows: the `mmvq-k80` FP32 arithmetic, attention per token, or launches |
| Prompt lookup: up to 5 drafts copied from earlier context | Not found | **ollama37** | Pure Go in the runner: match the last tokens against the sequence's history and propose the continuation, then check it with the existing batched forward. It needs no drafter, so every model gains it. One draft pays when acceptance exceeds the step-cost excess, 34–40 % at 2 tokens. Agent sessions that re-emit code are the case Strata measured (+6–11 %). Recurrent models wait for the replay row above |
| DFlash2: 7 drafts from one forward of a trained drafter | Not found | **skip** | It needs a drafter trained per model (`tools/dflash2_pack.py`) and pays on large Blackwell cards; on the K80 a 7-token check costs far more than 2.5× |
| Conditional CUDA graph: the draft loop on the GPU | Each draft is a host round trip | **skip** the conditional node (CUDA 12.4); **ollama37** for the idea | ggml has `argmax` and `get_rows`, so the k draft steps can chain in one graph on the GPU and copy back only k token ids instead of k logits rows. This targets the 13–19 % draft cost inferred above |
| `spec_prob` / `coupled_draft`: more drafts accepted under sampling | Greedy draft, exact-match check | **in ollama37** for correctness; **ollama37** for coupled sampling | With a greedy drafter, ollama37's exact match already equals `min(1, p/q)` in distribution. Coupled sampling, where the drafter samples with the target's chain and the same random number, raises acceptance at temperature above 0, which Claude Code uses. It is a Go change in `sample/` and `runner/ollamarunner/runner.go`; its gain is unmeasured |
| Bit-plane output head: a cheap bound prunes the vocabulary, then exact scores | Full logits to the host, sampling on the CPU | **skip** | It needs `sm_80` int8 tensor cores. The cheaper part, a GPU argmax that copies one id instead of 262,144 floats, folds into the draft-loop row |

## What I did

- Read ollama37's MTP drafting path and its measurements, and checked the draft loop
  (`runner/ollamarunner/runner.go:1084-1104`), the measured table (`docs/mtp-drafting.md:44-56`) and the CUDA-graph
  gate (`ggml-cuda.cu:3134-3140`) by hand.
- Read Strata's `mtp.hpp`, `verify.hpp`, `spec_prob.hpp`, `coupled_draft.hpp`, `dflash2.hpp`,
  `lookup_default.hpp` and `include/strata/kernels/vhead_bitplane.hpp` at commit `eb6613f`.
- Derived the draft-cost estimate and the lookup break-even from the measured numbers.

## What I could not do

- Measure the draft step's cost on the K80, or profile the 3-token check step per op: both need
  the GPU, which this study did not use.
- Count how often agent sessions repeat earlier text, which sets prompt lookup's acceptance:
  that needs real session logs replayed through a tokenizer.
- Check which ollama37 model files carry MTP tensors besides Gemma 4's merged drafter.

## What still needs doing

1. On the K80, time one draft step against a 1-token target step on `gemma4:31b`, and split it
   into the drafter forward, the logits copy and the Go argmax. This confirms or kills the 13–19 %
   inference.
2. Profile a 3-token check step per op against a 1-token step, at the context of the measured
   sessions.
3. Replay a few Claude Code sessions' token streams and count how often the last 3–4 tokens recur
   with a matching continuation: prompt lookup's acceptance.
4. Add per-position acceptance counts (#701 proposes them), so the draft depth can be chosen from
   data.
5. Then port in this order, benchmarking each against `main` by
   [porting-k80.md](../porting-k80.md): the on-GPU draft loop, prompt lookup, the recurrent-state
   replay, coupled sampling.
