/**
 * launches: does each model still decode in as few GPU launches as its stored
 * baseline (#660)?
 *
 *   npx tsx launches.ts [--models "a b"] [--update] [--output results/launches.json]
 */
import { ensureModel, unload } from './lib/ollama.js';
import { arg, flag, modelsArg, resolvePipelinePlan } from './lib/args.js';
import { launchesReport, publish, type LaunchRow } from './lib/report.js';
import { forEachModel } from './lib/run.js';
import { readBaselines, writeBaselines } from './lib/baselines.js';
import { runLaunchesStage } from './lib/stages.js';

async function main(): Promise<number> {
  const baseline = readBaselines();
  const update = flag('update');
  const rows: LaunchRow[] = [];
  const failures = { fail: (model: string, error: string) => rows.push({ model, verdict: `error: ${error}`, pass: false }) };
  const models = arg('scope') || arg('tag') ? resolvePipelinePlan().steps.map((s) => s.model) : modelsArg('OLLAMA37_THROUGHPUT_MODELS');
  await forEachModel(failures, models, async (model) => {
    try {
      await ensureModel(model);
      const row = await runLaunchesStage(model, baseline[model], update);
      if (update && row.measured !== undefined) baseline[model] = row.measured;
      rows.push(row);
    } finally {
      await unload(model);
    }
  });
  if (update) writeBaselines(baseline);
  const report = launchesReport(rows);
  publish(report);
  return report.exitCode;
}

process.exit(await main());
