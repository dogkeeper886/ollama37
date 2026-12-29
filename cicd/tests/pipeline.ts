/**
 * pipeline: scope-graded, model-first runner (#721). Loads each selected model
 * once at the default window, runs its default-window checks in place (infer,
 * short throughput, launches), captures the default-window GPU share, runs
 * window-changing checks (8k throughput, mcp-eval) while weights stay hot in OS
 * page cache, unloads once, and grades all replies in one judge pass.
 *
 *   npx tsx pipeline.ts [--scope core|coverage|active|throughput|mcp|moe-64k|all]
 *                       [--tag code1,code2] [--models "a b"]
 *                       [--checks infer,throughput,throughput-8k,throughput-64k,launches,mcp | all | auto]
 *                       [--num-ctx N] [--num-batch N] [--update] [--dry-run]
 *                       [--output results/pipeline.json]
 */
import { ensureModel, offload, unload } from './lib/ollama.js';
import { flag, intArg, resolvePipelinePlan, type CheckStage } from './lib/args.js';
import { readBaselines, writeBaselines } from './lib/baselines.js';
import { loadCases } from './lib/evalcase.js';
import { forEachModel, runPipeline } from './lib/run.js';
import { openMcpMenu, runInferStage, runLaunchesStage, runMcpStage, runThroughputStage } from './lib/stages.js';

const EVALS = 'evals';
const plan = resolvePipelinePlan();
const numCtx = intArg('num-ctx');
const numBatch = intArg('num-batch');
const update = flag('update');
const dryRun = flag('dry-run');

const allChecks = Array.from(new Set(plan.steps.flatMap((s) => s.stages)));

if (dryRun) {
  const lines = [
    `# pipeline (dry-run)`,
    '',
    `**scope=${plan.scope}${plan.tags.length ? ` tag=${plan.tags.join(',')}` : ''} checks=${allChecks.join(',')} — ${plan.steps.length} model(s)**`,
    '',
    '| Model | Stages |',
    '|---|---|',
    ...plan.steps.map((s) => `| ${s.model} | ${s.stages.join(', ')} |`),
    '',
  ];
  process.stdout.write(lines.join('\n'));
  process.exit(0);
}

const wantsLaunches = allChecks.includes('launches');
const wantsMcp = allChecks.includes('mcp');
const onlyMcp = allChecks.length === 1 && wantsMcp;

const cases = wantsMcp ? loadCases(EVALS) : [];
const mcp = wantsMcp ? await openMcpMenu() : {};
const skipGpu = onlyMcp && Boolean(mcp.precondition);

try {
  const code = await runPipeline(
    'pipeline',
    { scope: plan.scope, tags: plan.tags, checks: allChecks, skipGpu },
    async (run, extras) => {
      if (mcp.precondition) extras.mcpPrecondition = mcp.precondition;
      if (skipGpu) return;

      const baselines = wantsLaunches ? readBaselines() : {};
      await forEachModel(run, plan.steps.map((s) => s.model), async (model) => {
        const stages = new Set<CheckStage>(plan.steps.find((s) => s.model === model)!.stages);
        const had = await ensureModel(model);
        let loadedDefault = false;
        try {
          if (stages.has('infer')) {
            await runInferStage(run, model, had);
            loadedDefault = true;
          }
          if (stages.has('throughput')) {
            await runThroughputStage(run, model, {
              promptName: 'speech-rewrite',
              numCtx,
              numBatch,
              alreadyLoaded: loadedDefault,
            });
            if (!numCtx && !numBatch) loadedDefault = true;
          }
          if (stages.has('launches')) {
            const row = await runLaunchesStage(model, baselines[model], update);
            if (update && row.measured !== undefined) baselines[model] = row.measured;
            extras.launchRows.push(row);
          }

          let defaultGpuBar: number | undefined;
          if ((stages.has('throughput-8k') || stages.has('throughput-64k')) && loadedDefault && !numBatch) {
            defaultGpuBar = await offload(model);
          }

          if (stages.has('throughput-8k')) {
            await runThroughputStage(run, model, {
              promptName: 'farewell-summary',
              numCtx,
              numBatch,
              defaultGpuBar,
            });
          }
          if (stages.has('throughput-64k')) {
            await runThroughputStage(run, model, {
              promptName: 'farewell-summary-64k',
              numCtx,
              numBatch,
              defaultGpuBar,
            });
          }
          if (stages.has('mcp') && mcp.menu && !mcp.precondition) {
            extras.evalRows.push(...(await runMcpStage(model, cases, mcp.menu, numCtx)));
          }
        } finally {
          await unload(model);
        }
      });

      if (update && wantsLaunches) writeBaselines(baselines);
    },
  );
  await mcp.menu?.close();
  process.exit(code);
} catch (e) {
  await mcp.menu?.close();
  throw e;
}
