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
import { execFileSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { countedRequest, ensureModel, unload } from './lib/ollama.js';
import { arg, modelsArg } from './lib/run.js';

const CONTAINER = process.env.OLLAMA37_CONTAINER ?? 'ollama37';
const FILE = process.env.OLLAMA37_LAUNCH_FILE ?? '/tmp/ollama37-launches';
const BASELINE = resolve(dirname(fileURLToPath(import.meta.url)), 'launches.json');
// a numbered list keeps a raw continuation going: a model that stops before SHORT tokens leaves nothing to subtract.
// LONG stays at 30 because the server cuts a reply that repeats one token more than 30 times in a row
// (llm/server.go), and a model that repeats one token, as gemma4:31b does on this prompt, would return no token count.
const PROMPT = 'One hundred facts about lighthouses, numbered:\n\n1.';
const SHORT = 8;
const LONG = 30;

function readOnce(): number {
  let text: string;
  try {
    text = execFileSync('docker', ['exec', CONTAINER, 'cat', FILE], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
  } catch {
    if (!existsSync(FILE)) throw new Error(`no launch count in container ${CONTAINER} or at ${FILE}: is GGML_CUDA_LAUNCH_COUNT set?`);
    text = readFileSync(FILE, 'utf8');
  }
  return Number(text.trim());
}

/** The count once it stops moving: a request may answer before its last graph is counted. */
async function count(): Promise<number> {
  let last = readOnce();
  for (;;) {
    await new Promise((r) => setTimeout(r, 500));
    const now = readOnce();
    if (now === last) return now;
    last = now;
  }
}

async function launchesPerToken(model: string): Promise<number> {
  await countedRequest(model, PROMPT, SHORT);
  const c0 = await count();
  const n0 = await countedRequest(model, PROMPT, SHORT);
  const c1 = await count();
  const n1 = await countedRequest(model, PROMPT, LONG);
  const c2 = await count();
  if (c1 <= c0 || c2 <= c1) throw new Error(`launch count did not grow (${c0}, ${c1}, ${c2}): did the runner restart?`);
  if (!Number.isInteger(n0) || !Number.isInteger(n1)) throw new Error(`a reply carried no token count (${n0}, ${n1}): did the server cut it?`);
  if (n1 <= n0) throw new Error(`decoded ${n1} tokens on the long request, ${n0} on the short one`);
  return ((c2 - c1) - (c1 - c0)) / (n1 - n0);
}

const baseline: Record<string, number> = existsSync(BASELINE) ? JSON.parse(readFileSync(BASELINE, 'utf8')) : {};
const update = process.argv.includes('--update');
const rows: { model: string; measured?: number; baseline?: number; verdict: string; pass: boolean }[] = [];

for (const model of modelsArg('OLLAMA37_THROUGHPUT_MODELS')) {
  process.stderr.write(`--- ${model} ---\n`);
  try {
    await ensureModel(model);
    const measured = Math.round((await launchesPerToken(model)) * 10) / 10;
    const base = baseline[model];
    let verdict: string;
    let pass: boolean;
    if (update) {
      baseline[model] = measured;
      [verdict, pass] = ['baseline written', true];
    } else if (base === undefined) {
      [verdict, pass] = ['no baseline: run with --update', false];
    } else if (measured > base) {
      [verdict, pass] = [`${measured - base} more per token than the baseline: a fusion may be off`, false];
    } else if (measured < base) {
      [verdict, pass] = [`${base - measured} fewer per token: run with --update to lower the baseline`, true];
    } else {
      [verdict, pass] = ['matches the baseline', true];
    }
    rows.push({ model, measured, baseline: base, verdict, pass });
  } catch (e) {
    rows.push({ model, verdict: `error: ${e instanceof Error ? e.message : String(e)}`, pass: false });
  } finally {
    await unload(model);
  }
}

if (update) writeFileSync(BASELINE, JSON.stringify(Object.fromEntries(Object.entries(baseline).sort()), null, 2) + '\n');

const failed = rows.filter((r) => !r.pass).length;
const md = [
  '## launches',
  '',
  `**${rows.length} model(s), ${failed} failed**`,
  '',
  '| Model | Launches per token | Baseline | Verdict |',
  '|---|---|---|---|',
  ...rows.map((r) => `| ${r.model} | ${r.measured ?? '—'} | ${r.baseline ?? '—'} | ${r.verdict.replace(/\|/g, '\\|')} |`),
  '',
].join('\n');
process.stdout.write(md + '\n');
if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, md + '\n');
const out = arg('output');
if (out) {
  mkdirSync(dirname(resolve(out)), { recursive: true });
  writeFileSync(out, JSON.stringify({ test: 'launches', failed, results: rows }, null, 2));
}
process.exit(failed > 0 || rows.length === 0 ? 1 : 0);
