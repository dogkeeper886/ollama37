/**
 * mcp-eval: does the server carry a ported model's tool call through its whole path (#707)?
 *
 *   npx tsx mcp-eval.ts [--models "a b"] [--num-ctx N] [--output results/mcp-eval.json]
 *
 * Each case under evals/ (Claude Code's plugin eval schema 1.1, lib/evalcase.ts) runs
 * once per model, on a fresh load: first the question alone, for the prompt's size
 * without tools, then the conversation with the TestLink tool menu, streamed, on the
 * case's endpoint, with the case's follow-up message once the model answers. The runner saves what happened to results/mcp-eval/<model>/<case>/,
 * and each grader reads it:
 *
 *   show.json        /api/show: capabilities, renderer, parser, whether the template uses .Tools
 *   rounds.json      each round's whole prompt and what the server prefilled of it (from its
 *                    log), output, stop reason, content, thinking and calls, plus two
 *                    comparisons (lib/check.ts): toolsInPrompt, newTurnOnly
 *   tool_calls.json  each call, its arguments, where they break the tool's schema, its result
 *   stream.jsonl     the raw stream, one chunk or event per line
 *   grading.json     each grader's verdict and evidence
 *
 * TestLink must answer before any model loads: when it does not, the run reports an
 * error and fails without touching the GPU. --num-ctx overrides a case's window.
 */
import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { ensureModel, showModel, toolRounds, unload, type ModelShow } from './lib/ollama.js';
import { intArg, modelsArg } from './lib/args.js';
import { forEachModel, withYieldedGpu } from './lib/run.js';
import { Menu } from './lib/mcp.js';
import { mcpServers } from './lib/config.js';
import { newTurnOnly, schemaErrors, toolsInPrompt } from './lib/check.js';
import { prefillCounts } from './lib/gpu.js';
import { loadCases, type EvalCase } from './lib/evalcase.js';
import { grade } from './lib/graders.js';
import { evalReport, publish, type EvalRow } from './lib/report.js';
import { errorText } from './lib/errors.js';

const EVALS = 'evals';
const EVIDENCE = 'results/mcp-eval';
/** A read-only TestLink call: it answers only when TestLink is up and the key is valid. */
const PROBE = 'list_projects';

const cases = loadCases(EVALS);
const numCtx = intArg('num-ctx');

/** A folder name for the model: an uploaded artifact may not hold a colon. */
const folder = (model: string) => model.replace(/[^A-Za-z0-9._-]/g, '_');

const json = (dir: string, file: string, value: unknown) => writeFileSync(join(dir, file), JSON.stringify(value, null, 2) + '\n');

async function runCase(model: string, c: EvalCase, show: ModelShow, all: Menu): Promise<EvalRow> {
  const dir = join(EVIDENCE, folder(model), c.name);
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const menu = c.allowedTools ? all.only(c.allowedTools) : all;
  const window = numCtx ?? c.numCtx;
  const o = { options: { temperature: 0, seed: 0, ...(window ? { num_ctx: window } : {}) }, think: show.capabilities.includes('thinking'), maxRounds: c.maxTurns };

  // A fresh load per case: the cache holds nothing from an earlier case to make a round look cached.
  await unload(model);
  const alone = await toolRounds(model, c.endpoint, [c.prompt], undefined, { ...o, maxRounds: 1, maxTokens: 1 });
  const since = new Date();
  const t = await toolRounds(model, c.endpoint, [c.prompt, ...(c.followUp ? [c.followUp] : [])], menu, o);

  const answered = t.rounds.filter((r) => !r.error);
  const prefilled = await prefillCounts(since, answered.length);
  const rounds = answered.map((r, i) => ({ ...r, prefilled: prefilled?.[i] }));
  const reuse = newTurnOnly(rounds);
  const schemaOf = (name: string) => menu.tools.find((x) => x.function.name === name)?.function.parameters ?? {};
  const menuInPrompt = toolsInPrompt(answered[0]?.promptTokens, alone.rounds[0]?.error ? undefined : alone.rounds[0]?.promptTokens, menu.tools.length);
  json(dir, 'show.json', { model, ...show });
  json(dir, 'rounds.json', {
    endpoint: c.endpoint,
    tools: menu.tools.length,
    promptTokensWithoutTools: alone.rounds[0]?.promptTokens,
    withoutToolsError: alone.rounds[0]?.error,
    toolsInPrompt: menuInPrompt,
    newTurnOnly: reuse.pass,
    reuse: reuse.reuse,
    rounds: [...rounds, ...t.rounds.filter((r) => r.error)],
  });
  json(dir, 'tool_calls.json', t.calls.map((x) => ({
    round: x.round,
    name: x.name,
    arguments: x.arguments,
    schemaErrors: schemaErrors(x.arguments, schemaOf(x.name) as Parameters<typeof schemaErrors>[1]),
    isError: x.result.isError,
    result: x.result.content.slice(0, 2000),
  })));
  writeFileSync(join(dir, 'stream.jsonl'), t.stream.join('\n') + '\n');

  const grading = grade(c.graders, dir, t.calls);
  json(dir, 'grading.json', grading);
  process.stderr.write(`  ${c.name}: ${grading.summary.passed}/${grading.summary.total} passed\n`);
  return { model, case: c.name, grading };
}

async function main(): Promise<number> {
  const rows: EvalRow[] = [];
  let menu: Menu | undefined;
  let precondition: string | undefined;
  try {
    menu = await Menu.open(mcpServers());
    const probe = await menu.call(PROBE, {});
    if (probe.isError) precondition = `${PROBE}: ${probe.content.slice(0, 300)}`;
  } catch (e) {
    precondition = `the MCP server did not start: ${errorText(e)}`;
  }

  let errors = {};
  if (!precondition && menu) {
    const all = menu;
    const failures = { fail: (model: string, error: string) => void rows.push({ model, case: '*', error }) };
    errors = await withYieldedGpu(() =>
      forEachModel(failures, modelsArg('OLLAMA37_MCP_MODELS'), async (model) => {
        await ensureModel(model);
        const show = await showModel(model);
        for (const c of cases) rows.push(await runCase(model, c, show, all));
        await unload(model);
      }),
    );
  }
  await menu?.close();

  const report = evalReport(rows, { precondition, ...errors });
  publish(report);
  return report.exitCode;
}

process.exit(await main());
