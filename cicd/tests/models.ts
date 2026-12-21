/**
 * models: does this build load each model, answer in language, and use the GPU as
 * it should (#542)? One model is an inference test; the runner's list is the fleet.
 *
 *   npx tsx models.ts [--models "a b c"] [--output results/models.json]
 */
import { ensureModel, unload } from './lib/ollama.js';
import { modelsArg } from './lib/args.js';
import { forEachModel, runTest } from './lib/run.js';
import { runInferStage } from './lib/stages.js';

process.exit(await runTest('models', (run) =>
  forEachModel(run, modelsArg('OLLAMA37_MODELS'), async (model) => {
    const had = await ensureModel(model);
    try {
      await runInferStage(run, model, had);
    } finally {
      await unload(model);
    }
  }),
));
