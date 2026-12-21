/**
 * throughput: how fast does each model prefill and decode on this card, and is
 * what it decodes still language (#542)?
 *
 *   npx tsx throughput.ts [--models "a b"] [--prompt NAME] [--num-ctx N] [--num-batch N]
 *                         [--output results/throughput.json]
 */
import { ensureModel, unload } from './lib/ollama.js';
import { arg, intArg, modelsArg } from './lib/args.js';
import { forEachModel, runTest } from './lib/run.js';
import { promptNames } from './lib/prompts.js';
import { runThroughputStage } from './lib/stages.js';

const DEFAULT_PROMPT = 'speech-rewrite';
const name = arg('prompt') ?? DEFAULT_PROMPT;
if (!promptNames().includes(name)) throw new Error(`--prompt must be one of ${promptNames().join(', ')}, got "${name}"`);
const numBatch = intArg('num-batch');
const numCtx = intArg('num-ctx');

process.exit(await runTest(name === DEFAULT_PROMPT ? 'throughput' : `throughput (${name})`, (run) =>
  forEachModel(run, modelsArg('OLLAMA37_THROUGHPUT_MODELS'), async (model) => {
    await ensureModel(model);
    try {
      await runThroughputStage(run, model, { promptName: name, numCtx, numBatch });
    } finally {
      await unload(model);
    }
  }),
));
