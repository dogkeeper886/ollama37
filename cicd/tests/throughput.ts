/**
 * throughput: how fast does each model prefill and decode on this card, and is
 * what it decodes still language (#542)?
 *
 *   npx tsx throughput.ts [--models "a b"] [--prompt NAME] [--num-ctx N] [--num-batch N]
 *                         [--output results/throughput.json]
 *
 * Default: the speech-rewrite prompt (~870 tokens in, 100 out). --prompt
 * farewell-summary runs a long context instead (~8k tokens in, 100 out), with the
 * window it needs set in prompts.yaml. Per model: pull if missing → on a long
 * context, load at the default window for the GPU share to keep → load with the
 * options that decide the VRAM reservation → generate → speed, GPU share and
 * per-die VRAM → unload. Every reply is checked and judged by the run.
 */
import { ensureModel, generate, load, loadDefault, offload, unload } from './lib/ollama.js';
import { arg, intArg, modelsArg, sizeOptions } from './lib/args.js';
import { forEachModel, runTest } from './lib/run.js';
import { prompt, promptNames } from './lib/prompts.js';
import { serverVram } from './lib/gpu.js';
import { inWindow, onGpu } from './lib/check.js';

const DEFAULT_PROMPT = 'speech-rewrite';
const name = arg('prompt') ?? DEFAULT_PROMPT;
if (!promptNames().includes(name)) throw new Error(`--prompt must be one of ${promptNames().join(', ')}, got "${name}"`);
const numBatch = intArg('num-batch');
// A prompt that sets its own window is a long context; --num-ctx overrides it.
const ownCtx = Number(prompt(name).options.num_ctx ?? 0) || undefined;
const numCtx = intArg('num-ctx') ?? ownCtx;
const options = sizeOptions(numCtx, numBatch);

process.exit(await runTest(name === DEFAULT_PROMPT ? 'throughput' : `throughput (${name})`, (run) =>
  forEachModel(run, modelsArg('OLLAMA37_THROUGHPUT_MODELS'), async (model) => {
    await ensureModel(model);
    // A model may keep weights in host RAM by design, as qwen4 keeps its n-gram table (#646), so the GPU share
    // it holds at the server's default window is the bar a long window must keep (#663).
    let bar = 100;
    if (ownCtx) {
      await loadDefault(model, sizeOptions(undefined, numBatch));
      bar = await offload(model);
    }
    // The request that loads a model reserves its compute graph, so the options
    // that size it go on the load, not only on the timed request.
    await load(model, name, { options });
    const r = await generate(run, model, name, { options });
    const gpu = await offload(model);
    const vram = serverVram();
    r.metrics.gpuPct = gpu;
    r.metrics.vramMib = `${vram.totalMib}/${vram.dies}die`;
    if (numCtx) r.checks.window = inWindow(r.metrics.inTokens, numCtx);
    if (ownCtx) r.checks.gpu = onGpu(gpu, bar);
    await unload(model);
  }),
));
