/**
 * models: does this build load each model, answer in language, and use the GPU as
 * it should (#542)? One model is an inference test; the runner's list is the fleet.
 *
 *   npx tsx models.ts [--models "a b c"] [--output results/models.json]
 *
 * Per model: pull if missing → generate('short-answer') → check + judge (by the
 * run) → weights resident, no die wasted → the model's own paths, if prompts.yaml
 * names any (gemma4:12b's image and audio, qwen3.8:27b's tool call) → unload. A
 * wrong answer passes; a reply that is not language, or a refusal, does not.
 */
import { converse, ensureModel, generate, load, unload } from './lib/ollama.js';
import { prompt, promptsFor } from './lib/prompts.js';
import { Menu } from './lib/mcp.js';
import { modelsArg } from './lib/args.js';
import { forEachModel, runTest } from './lib/run.js';
import { serverVram } from './lib/gpu.js';
import { fits, placement } from './lib/check.js';

/** The prompt every model answers; a reload loads the model for it again. */
const PROMPT = 'short-answer';

process.exit(await runTest('models', (run) =>
  forEachModel(run, modelsArg('OLLAMA37_MODELS'), async (model) => {
    const had = await ensureModel(model);
    const r = await generate(run, model, PROMPT);
    let vram = serverVram();
    // Placement is not deterministic: now and then a model spills onto one die more
    // than it needs. Reload once before calling it a regression.
    if (!fits(vram, model)) {
      await unload(model);
      await load(model, PROMPT);
      vram = serverVram();
    }
    Object.assign(r.checks, placement(vram, model));
    r.metrics.model = had;
    // Model-specific paths, while the weights are resident.
    for (const name of promptsFor(model)) {
      const p = prompt(name);
      if (p.tools.length) await converse(run, model, name, Menu.local(p.tools));
      else await generate(run, model, name);
    }
    await unload(model);
  }),
));
