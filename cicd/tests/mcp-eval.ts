/**
 * mcp-eval: does the server carry a ported model's tool call through its whole path (#707)?
 *
 *   npx tsx mcp-eval.ts [--models "a b"] [--num-ctx N] [--output results/mcp-eval.json]
 */
import { ensureModel, unload } from './lib/ollama.js';
import { intArg, modelsArg } from './lib/args.js';
import { forEachModel, withYieldedGpu } from './lib/run.js';
import { loadCases } from './lib/evalcase.js';
import { evalReport, publish, type EvalRow } from './lib/report.js';
import { openMcpMenu, runMcpStage } from './lib/stages.js';

const EVALS = 'evals';
const cases = loadCases(EVALS);
const numCtx = intArg('num-ctx');

async function main(): Promise<number> {
  const rows: EvalRow[] = [];
  const { menu, precondition } = await openMcpMenu();
  let errors = {};
  if (!precondition && menu) {
    const failures = { fail: (model: string, error: string) => void rows.push({ model, case: '*', error }) };
    errors = await withYieldedGpu(() =>
      forEachModel(failures, modelsArg('OLLAMA37_MCP_MODELS'), async (model) => {
        try {
          await ensureModel(model);
          rows.push(...(await runMcpStage(model, cases, menu, numCtx)));
        } finally {
          await unload(model);
        }
      }),
    );
  }
  await menu?.close();

  const report = evalReport(rows, { precondition, ...errors });
  publish(report);
  return report.exitCode;
}

process.exit(await main());
