# MTP drafting with Gemma 4

Gemma 4 has a small MTP drafter that guesses the next tokens from the model's last hidden state. With drafting
on, the model checks the guesses in one batch and keeps a guess only while it equals the model's own sample,
so every returned token is the token the model would have produced. On the K80, one draft per step
raised `gemma4:31b`'s decode from 5.00 to 5.75 tok/s in a Claude Code session (#461). Prefill stays the
same.

## When it runs

Drafting runs only when all three gates pass. Otherwise the runner works as it does without drafting.

| Gate | Default |
|---|---|
| `OLLAMA_DRAFTS` is above 0, or on non-Kepler GPUs (`sm_61`, `sm_86`, etc.) the manifest sets `draft_num_predict` above 0 and MoE routed experts stay in VRAM | 0 (off) on Kepler and CPU-spilled MoE; manifest `draft_num_predict` when model fits in VRAM on non-Kepler (explicit `OLLAMA_DRAFTS` overrides) |
| The model type has drafter code | `gemma4` only |
| The model carries a drafter: either a bundled `application/vnd.ollama.image.draft` manifest layer (`gemma4:e4b`, `gemma4:26b`, #762) or merged `gemma4.draft.*` settings and `draft.*` tensors | library `gemma4:e4b` and `gemma4:26b` ship bundled `draft` layers; build `gemma4:31b-mtp` below if needed |

![Loading: which model gets an MTP drafter](diagrams/png/mtp-load.png)

## Build gemma4:31b-mtp

Google publishes the 31B drafter as `google/gemma-4-31B-it-assistant` (Apache 2.0), and Hugging Face hosts
GGUF copies of it. The measurements used a Q8_0 copy (515 MB), whose weights the K80 kernels read.

```bash
TARGET=$(ollama show --modelfile gemma4:31b | awk '/^FROM /{print $2; exit}')
go run ./cmd/mergedraft "$TARGET" gemma-4-31B-it-assistant.Q8_0.gguf gemma4-31b-mtp.gguf
ollama show --modelfile gemma4:31b | sed "0,/^FROM /s|^FROM .*|FROM $PWD/gemma4-31b-mtp.gguf|" > Modelfile.mtp
ollama create gemma4:31b-mtp -f Modelfile.mtp
```

The merged file holds both models, about 20.4 GB, and `ollama create` copies it into the model store. The
generated Modelfile keeps `gemma4:31b`'s renderer, parser and sampling parameters. The `sed` replaces only the
first `FROM` line, the model's, so a model with a vision projector, such as `gemma4:26b`, keeps its second one.
For `gemma4:26b`, the drafter is the blob of the `application/vnd.ollama.image.draft` layer in the model's
manifest, and its Modelfile's `PARAMETER draft_num_predict 3`, which ollama37 does not read, can go.

## Turn it on

Set `OLLAMA_DRAFTS=1` in the server's environment: a systemd drop-in with `Environment=OLLAMA_DRAFTS=1`, or
`-e OLLAMA_DRAFTS=1` on `docker run`. The server log shows `mtp: drafting drafts=1` when the model loads,
and one `mtp: drafts ... proposed=... accepted=...` line per request.

## Measured on the K80

The same Claude Code session on `gemma4:31b`, across three K80 dies, with 0 to 3 drafts per step:

| Drafts per step | Decode tok/s | Drafts accepted | Prefill tok/s |
|---|---:|---:|---:|
| 0 | 5.00 | – | 28.0 |
| 1 | **5.75** | 76 % | 26.0 |
| 2 | 4.72 | 65 % | 26.2 |
| 3 | 4.44 | 55 % | 26.3 |

The decode rate divides the decoded tokens by the time from when each request finishes its prefill to when it
completes, so the time it spends drafting counts. Claude Code samples its replies, so each session took its own
path (8 to 16 requests), and only the rates compare. The model accepts each extra draft less often, and
checking 3 or 4 tokens costs 2.1× and 2.5× a 1-token step, so 1 draft per step is the setting that pays.

On the MoE `gemma4:26b`, drafting runs but does not pay (#717). On three dies at 64K context, six prompts at
the model's own sampling settings accepted 75.6 % of drafts (63–96 % by prompt), yet decoded 0.84–1.00× as
fast as without drafting, because a 1-draft step costs about 1.95× a 1-token step: ggml's generic loop runs
the check's experts one at a time, and the dense weights, all q8_0, miss the 2–4-token K80 kernel, which takes
only q4_K and q6_K.

## How a decode step works

The model checks the last token and its drafts in one batch, keeping the logits at every position. The runner
samples each position in turn, accepts drafts while they equal the samples, returns the first sample that
differs too, removes the rejected drafts from the cache, and drafts again from the hidden state at the last
accepted position. With drafting on, the runner computes each batch in step instead of building the next
one ahead.

![One decode step with drafting on](diagrams/png/mtp-decode-step.png)

The drafter takes the next token through the target's embedding table, joins it with the target's hidden
state, and runs 4 layers that only query: they read the target's cache through a read-only pass, the sliding
layers from the target's second-to-last layer and the full layer from its last.

![One drafter step: Draft.Forward](diagrams/png/mtp-draft-forward.png)

## Limits

- Only Gemma 4 has drafter code. The MoE `gemma4:26b` drafts slower than it decodes until the check has K80
  kernels for 2–4 tokens of its experts and its q8_0 weights (#717).
- Models with recurrent layers, such as Qwen 3.5's DeltaNet, need their state rolled back on a rejected
  draft, and this loop rolls back only the KV cache.
- `OLLAMA_DRAFTS` applies to every drafter-carrying model the server loads; only the server's environment sets
  it.
- The K80 kernels for 2–4 tokens are Kepler only; other GPUs check drafts through ggml's own kernels.
- The measurements used one slot (`OLLAMA_NUM_PARALLEL=1`).
