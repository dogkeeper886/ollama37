# #705 — Produce several tokens per pass

ollama37 already has the core of this idea: Gemma 4's MTP drafter proposes tokens and one
batched forward checks them ([mtp-drafting.md](../mtp-drafting.md), #461). One draft per step
decodes 15 % faster on `gemma4:31b`; two or three drafts are slower. Three gaps keep the gain
small. The draft step costs more than its arithmetic: with drafting on, each graph is built only
after the last one finishes, every check makes the output die re-capture the draft's CUDA graph,
and the check itself runs without CUDA graphs. The check grows with each token although it reads
each weight once, by inference because the K80's 1-token path is limited by arithmetic, not by
memory. And DeltaNet models cannot draft, though the Qwen 3.5-family files on the K80 host already
carry an MTP block that ollama37 skips. On MoE models a fourth gap comes first: the K80 has no
expert kernel for 2–4 tokens, so a check falls to a loop with two host syncs per expert matmul.
All four fit in ollama37, and prompt lookup, which needs no drafter, simulates at 1.11–1.14× on
agent turns.

## What ollama37 does today

- **Drafter.** Only Gemma 4 has drafter code, and drafting runs only with `OLLAMA_DRAFTS` > 0 and a
  model file that carries `draft.*` tensors (`docs/mtp-drafting.md:11-17`,
  `model/models/gemma4/model_draft.go:29-33,85-87`). No library model ships one.
- **Draft loop.** `draft()` runs one drafter forward per draft, copies the full 262,144-word
  logits row and the hidden state to the host, and takes the argmax in a Go loop
  (`runner/ollamarunner/runner.go:1084-1104`). The next token's embedding comes from the target's
  table (`model/models/gemma4/model_draft.go:65`), which is q6_K, 1.1 GiB, and sits on the CPU
  with the other inputs; CUDA's `GET_ROWS` takes no q6_K (`ggml-cuda.cu:4255-4271`).
- **Build order.** With drafting on, the runner builds each batch only after the last one
  finishes (`docs/mtp-drafting.md:61-64`), so graph building no longer overlaps compute.
- **Check.** The next batch is `[next, d1..dk]` in one forward; `specDecode` keeps a draft while
  the sampler's pick equals it (`runner/ollamarunner/runner.go:1006-1078`). At temperature 0 that is greedy; above 0
  it matches speculative sampling in distribution, because the drafter's pick is greedy.
- **Rollback.** Rejected drafts' cells leave the KV cache (`runner/ollamarunner/runner.go:1033-1039`,
  `kvcache/causal.go:1044-1096`). Recurrent models are refused, because only the KV cache rolls
  back (`docs/mtp-drafting.md:76-82`).
- **Bit-exact check.** The 2–4-token K80 kernels run each column with the batch-1 arithmetic, for
  q4_K and q6_K weights (`ml/backend/ggml/ggml/src/ggml-cuda/mmvq-k80.cu:682-686,941-949`), and
  attention runs the 1-token kernel per token for 2–4 query tokens (`ggml-cuda.cu:2378-2405`).
  Other weight types and more than 4 tokens use ggml's generic path. Every `gemma4:31b` layer
  weight is q4_K or q6_K (its GGUF header), so the whole check runs on `mmvq_k80_ny`, which reads
  each weight once for all 2–4 inputs (commit `60e8947e`); the drafter's q8_0 runs on the 1-token
  K80 kernel (`mmvq-k80.cu:585-586`).
- **MoE checks.** At 2–4 tokens an expert matmul takes neither the 1-token K80 kernel, which
  needs one token (`mmvq-k80.cu:661-672`), nor `mmid-k80`, which starts at 64, and MMQ is off on
  `sm_37`. It falls to ggml's generic loop, which copies the routing ids to the host and back
  with two stream syncs per expert matmul (`ggml-cuda.cu:2578-2606`) and runs each used expert
  on its own: about 240 syncs per check step on `qwen3.6:35b`. The 1.34–1.40× was measured on
  dense `gemma4:31b`; no MoE check has been measured.
- **CUDA graphs.** A batch of more than 1 token is never captured (`ggml-cuda.cu:3134-3140`), so
  every die runs the check without graphs. A 1-token draft step can be captured, but the check
  overwrites the saved node properties the next draft is compared against
  (`ggml-cuda.cu:3258-3269`), so the output die re-captures the draft graph on every step.
- **MTP blocks in the Qwen files.** `qwen3.6:35b`, `ornith-1.5:35b`, `qwen4:35b-a3b` and
  `qwen3.6:27b` each carry one (`nextn_predict_layers` = 1): `nextn.eh_proj`, `enorm`, `hnorm`
  and a full attention layer with its MoE or FFN. ollama37 skips allocating it
  (`ml/backend/ggml/ggml.go:200-221`, #489).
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
draft itself at about 13–19 % of a 1-token step, 26–38 ms. The two measurements came from
different runs, so this needs a direct measurement. From the code, the 1 MiB logits copy, its
conversion and the Go argmax are about 1 ms, and the drafter's 515 MB of q8_0 weights a few ms; the
rest would be the serialized graph builds, the per-step re-capture and the check without graphs,
which no measurement has split yet. A 1-token step reads 17.4 GiB of weights, its layers and output head, in 200 ms, about
93 GB/s, while one die peaks at 240 GB/s and the dies take turns, so the 1-token path is limited by
arithmetic or latency, not memory. That fits a 2-token check costing 1.34–1.40× though it reads
each weight once (an inference).

**Prompt lookup, simulated.** Each step proposes the token that followed the last earlier match
of the previous n tokens in the conversation, and a right proposal adds a token to the step; the
step costs 1.34–1.40× with a proposal and 1× without. Tokens are words from a GPT-style
pre-tokenizer, a proxy for each model's own tokens.

| Turns simulated | Tokens | n | Steps with a proposal | Proposals right | Decode speed |
|---|--:|--:|--:|--:|--:|
| Claude's turns, the 5 largest ollama37 Claude Code transcripts | 1.6 M | 3 | 55 % | 64 % | 1.11–1.14× |
| same | 1.6 M | 4 | 42 % | 72 % | 1.11–1.14× |
| Local-model turns (`gemma4:26b`, `gpt-oss:20b`), all 6 sessions found | 2.0 K | 3 | 9 % | 43 % | 1.00–1.01× |

The agent turns gain because edits copy file text the session read earlier. The local-model turns
are 9 short replies, too few to confirm or refute that.

## Verdict per row

| Strata row | ollama37 today | Verdict | Why, and what a port needs |
|---|---|---|---|
| `Mtp`: the model's MTP layer drafts up to 3 tokens | Gemma 4 only, a fixed number of drafts | **in ollama37** (Gemma 4); **ollama37** for DeltaNet models | Strata drafts on Qwen DeltaNet models because its check leaves the recurrent state alone and its commit replays the accepted tokens from stored inputs (`include/strata/core/verify.hpp`, the STATE paragraph). ollama37 refuses recurrent models for lack of that rollback. Porting the replay into `kvcache/recurrent_checkpoints.go`'s path would let `ornith-1.5:35b` and `qwen3.6:35b` draft, and their files already carry an MTP block, which ollama37 skips today (`ml/backend/ggml/ggml.go:200-221`, #489). Being MoE models, they also need a K80 expert kernel for 2–4 tokens first (see "MoE checks") |
| Verify window: T tokens in one pass, bit for bit greedy | One batched forward; bit-exact for q4_K and q6_K at 2–4 tokens | **in ollama37**; the cost growth is **ollama37** work | Strata's window costs the dense weights read once. ollama37's 3-token step costs 2.1×, not near 1×, so the second draft cannot pay at 65 % acceptance. The check already reads each weight once; by inference its extra cost is the K80's arithmetic, since a 1-token step runs well under a die's memory bandwidth. A per-op profile of the check would confirm it and show attention's share |
| Prompt lookup: up to 5 drafts copied from earlier context | Not found | **ollama37** | Pure Go in the runner: match the last tokens against the sequence's history and propose the continuation, then check it with the existing batched forward. It needs no drafter, so every model gains it. One draft pays when acceptance exceeds the step-cost excess, 34–40 % at 2 tokens. A simulation on Claude Code transcripts (below) gives 1.10–1.14× on agent turns, near Strata's +6–11 %. Recurrent models wait for the replay row above, and MoE models for a 2–4-token expert kernel |
| DFlash2: 7 drafts from one forward of a trained drafter | Not found | **skip** | It needs a drafter trained per model (`tools/dflash2_pack.py`) and pays on large Blackwell cards; on the K80 a 7-token check costs far more than 2.5× |
| Conditional CUDA graph: the draft loop on the GPU | Each draft is a host round trip | **skip** the conditional node (CUDA 12.4); **ollama37** for the idea | ggml has `argmax` and `get_rows`, so the k draft steps can chain in one graph and copy back only k token ids instead of k logits rows. Two limits: each draft still looks up its next token's embedding on the CPU, because the target's q6_K table sits there and CUDA's `GET_ROWS` takes no q6_K; and at one draft the copy it saves is about 1 ms. The larger draft-side costs, the serialized builds and the per-step re-capture, need a cache of several CUDA graphs per die (#703's step 2) and graph building ahead of compute again |
| `spec_prob` / `coupled_draft`: more drafts accepted under sampling | Greedy draft, exact-match check | **in ollama37** for correctness; **ollama37** for coupled sampling | With a greedy drafter, ollama37's exact match already equals `min(1, p/q)` in distribution. Coupled sampling, where the drafter samples with the target's chain and the same random number, raises acceptance at temperature above 0, which Claude Code uses. It is a Go change in `sample/` and `runner/ollamarunner/runner.go`; its gain is unmeasured |
| Bit-plane output head: a cheap bound prunes the vocabulary, then exact scores | Full logits to the host, sampling on the CPU | **skip** | It needs `sm_80` int8 tensor cores. The cheaper part, a GPU argmax that copies one id instead of 262,144 floats, folds into the draft-loop row |

## What I did

- Read ollama37's MTP drafting path and its measurements, and checked the draft loop
  (`runner/ollamarunner/runner.go:1084-1104`), the measured table (`docs/mtp-drafting.md:44-56`) and the CUDA-graph
  gate (`ggml-cuda.cu:3134-3140`) by hand.
- Read Strata's `mtp.hpp`, `verify.hpp`, `spec_prob.hpp`, `coupled_draft.hpp`, `dflash2.hpp`,
  `lookup_default.hpp` and `include/strata/kernels/vhead_bitplane.hpp` at commit `eb6613f`.
- Derived the draft-cost estimate and the lookup break-even from the measured numbers.
- In a second pass, read the GGUF headers of `gemma4:31b` and the Qwen 3.5-family files (file
  reads only), traced the drafter's embedding lookup, the CUDA graph property check, CUDA's
  `GET_ROWS` types, the K80 kernels' type and token gates and the generic expert path, and read
  commit `60e8947e`.
- Simulated prompt lookup on Claude Code transcripts on this host: the 5 largest from this repo,
  and the 6 that ran on a local model.

## What I could not do

- Measure the draft step's cost on the K80, or profile the 3-token check step per op: both need
  the GPU, which this study did not use.
- Count how often agent sessions repeat earlier text, which sets prompt lookup's acceptance:
  that needs real session logs replayed through a tokenizer.

## What still needs doing

1. On the K80, time one drafting step on `gemma4:31b` with `OLLAMA_DEBUG=2` timestamps, split
   into the check's build and compute and the draft's build, compute and readback, and count the
   CUDA graph captures per step. This confirms or kills the 13–19 % inference and picks the first
   fix.
2. Profile a 2- and a 3-token check per op against a 1-token step, at the context of the measured
   sessions.
3. Collect a few longer Claude Code sessions on a local model, and rerun the prompt-lookup
   simulation on them with the model's own tokenizer.
4. Add per-position acceptance counts (#701 proposes them), so the draft depth can be chosen from
   data.
5. Then port in this order, benchmarking each against `main` by
   [porting-k80.md](../porting-k80.md): the CUDA graph cache of several graphs per die (shared with #703), prompt
   lookup for attention-only dense models, a K80 expert kernel for 2–4 tokens with routing on the
   GPU, the recurrent-state replay with the Qwen MTP block, the on-GPU draft loop, coupled
   sampling.
