/**
 * launches: does each model still decode in as few GPU launches as its stored
 * baseline (#660)?
 *
 *   npx tsx launches.ts [--models "a b"] [--update] [--output results/launches.json]
 *
 * Every fusion in ggml-cuda.cu saves launches, and an edit that reorders the
 * nodes a fusion matches turns it off with no other sign than a few percent of
 * decode on the K80, inside the spread between runs. A build's launches per decoded token come out the same on every run, so
 * this test fails the model whose count grows. The server under test must run
 * with GGML_CUDA_LAUNCH_COUNT set (cicd/scripts/launch-count.sh on); the test
 * reads that file inside the container, or on this host when no container runs.
 *
 * Per model: pull if missing → warm the prompt into the cache → decode SHORT
 * tokens, then LONG, reading the count around each → launches per token is the
 * difference between the two requests over the difference in tokens decoded, so
 * the one-token prefill and anything else both requests share cancel → compare
 * with launches.json → unload. --update writes the measured counts back to
 * launches.json. The test reads no model text, so nothing is judged.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { countedRequest, ensureModel, unload } from './lib/ollama.js';
import { modelsArg } from './lib/args.js';
import { publish } from './lib/report.js';
import { launchCount } from './lib/gpu.js';
import { launches } from './lib/check.js';
import { launchesText } from './lib/prompts.js';
import { forEachModel } from './lib/run.js';

const BASELINE = resolve(dirname(fileURLToPath(import.meta.url)), 'launches.json');
// The prompt (prompts.yaml) is a numbered list, which keeps a raw continuation going past SHORT tokens.
// LONG stays at 30 because the server cuts a reply that repeats one token more than 30 times in a row
// (llm/server.go), and a model that repeats one token, as gemma4:31b does on this prompt, would return no token count.
const PROMPT = launchesText();
const SHORT = 8;
const LONG = 30;

async function launchesPerToken(model: string): Promise<number> {
  await countedRequest(model, PROMPT, SHORT);
  const c0 = await launchCount();
  const n0 = await countedRequest(model, PROMPT, SHORT);
  const c1 = await launchCount();
  const n1 = await countedRequest(model, PROMPT, LONG);
  const c2 = await launchCount();
  if (c1 <= c0 || c2 <= c1) throw new Error(`launch count did not grow (${c0}, ${c1}, ${c2}): did the runner restart?`);
  if (!Number.isInteger(n0) || !Number.isInteger(n1)) throw new Error(`a reply carried no token count (${n0}, ${n1}): did the server cut it?`);
  if (n1 <= n0) throw new Error(`decoded ${n1} tokens on the long request, ${n0} on the short one`);
  return ((c2 - c1) - (c1 - c0)) / (n1 - n0);
}

interface Row { model: string; measured?: number; baseline?: number; verdict: string; pass: boolean }

/** One model's row: its launches per token against `base`, or, with --update, the baseline it writes. */
async function measure(model: string, base: number | undefined, update: boolean): Promise<Row> {
  await ensureModel(model);
  const measured = Math.round((await launchesPerToken(model)) * 10) / 10;
  const { pass, reason: verdict } = update ? { pass: true, reason: 'baseline written' } : launches(measured, base);
  return { model, measured, baseline: base, verdict, pass };
}

/** The markdown report: the counts, then one row per model. */
function render(rows: Row[], failed: number): string {
  return [
    '## launches',
    '',
    `**${rows.length} model(s), ${failed} failed**`,
    '',
    '| Model | Launches per token | Baseline | Verdict |',
    '|---|---|---|---|',
    ...rows.map((r) => `| ${r.model} | ${r.measured ?? '—'} | ${r.baseline ?? '—'} | ${r.verdict.replace(/\|/g, '\\|')} |`),
    '',
  ].join('\n');
}

/** Measure every model, write the baselines with --update, report; the exit code. */
async function main(): Promise<number> {
  const baseline: Record<string, number> = existsSync(BASELINE) ? JSON.parse(readFileSync(BASELINE, 'utf8')) : {};
  const update = process.argv.includes('--update');
  const rows: Row[] = [];
  const failures = { fail: (model: string, error: string) => rows.push({ model, verdict: `error: ${error}`, pass: false }) };
  await forEachModel(failures, modelsArg('OLLAMA37_THROUGHPUT_MODELS'), async (model) => {
    try {
      const row = await measure(model, baseline[model], update);
      if (update) baseline[model] = row.measured!;
      rows.push(row);
    } finally {
      await unload(model);
    }
  });
  if (update) writeFileSync(BASELINE, JSON.stringify(Object.fromEntries(Object.entries(baseline).sort()), null, 2) + '\n');
  const failed = rows.filter((r) => !r.pass).length;
  publish(render(rows, failed), { test: 'launches', failed, results: rows });
  return failed > 0 || rows.length === 0 ? 1 : 0;
}

process.exit(await main());
