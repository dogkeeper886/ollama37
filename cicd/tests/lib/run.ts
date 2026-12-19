/**
 * A test run, start to finish (#542).
 *
 *   runTest('models', body)
 *     ├─ yield GPU          cicd/scripts/gpu-yield.sh
 *     ├─ body: generate(model, name) → reply → check → recorded
 *     ├─ start the judge    cicd/scripts/judge-up.sh
 *     ├─ judge every recorded reply
 *     ├─ remove the judge   cicd/scripts/judge-down.sh
 *     ├─ restore GPU        cicd/scripts/gpu-restore.sh
 *     └─ report + exit      "N models, N judged, K failed"
 *
 * The judge runs on its own server, the digest-pinned JUDGE_IMAGE started by
 * judge-up.sh, so no build moves it; the GPU goes back to the host's own server
 * only after the last verdict (#597). A test cannot skip it: generate() records
 * into the run, and runTest judges every record before it reports. The run fails
 * on a failed check, a "no", an abstain, a model that errored, or a run that
 * recorded no reply at all -- "0 failed" means every reply was checked and judged.
 */
import { spawnSync } from 'node:child_process';
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readable, type Reply, type Verdict } from './check.js';
import { judge, closeJudge, type Judgment } from './judge.js';

export interface Result {
  model: string;
  prompt: string;
  judgeName: string;
  /** The judge's answer that passes the reply (prompts.yaml). */
  judgePass: 'yes' | 'no';
  reply: Reply;
  /** `content` is the script check generate() ran; a test may add its own (never remove). */
  checks: Record<string, Verdict>;
  metrics: { inTokens: number; outTokens: number; prefillTps: number; decodeTps: number } & Record<string, unknown>;
  /** What the reply must rest on, for a grounded judge: the tool result the model was given. */
  groundedOn?: string;
  /** `not-judged`: the script check already failed it, so it was never sent. Never passes. */
  judge: Judgment | { verdict: 'pending' | 'not-judged'; reason: string };
  pass: boolean;
}

type Recorded = Omit<Result, 'checks' | 'judge' | 'pass'> & { judgeTemplate: string; check: Verdict };

interface Run { test: string; results: Result[]; templates: Map<Result, string>; errors: { model: string; error: string }[] }
let current: Run | undefined;

/** Called by generate() before it asks the model: outside a run no one would judge the reply. */
export function assertInRun(): Run {
  if (!current) throw new Error('generate() only runs inside runTest(): outside it no reply would be judged');
  return current;
}

/** Called by generate() with the reply. */
export function record(r: Recorded): Result {
  const run = assertInRun();
  const { judgeTemplate, check, ...rest } = r;
  const result: Result = { ...rest, checks: { content: check }, judge: { verdict: 'pending', reason: 'not judged yet' }, pass: false };
  run.results.push(result);
  run.templates.set(result, judgeTemplate);
  return result;
}

/** Run `each` for every model, recording a model that throws as a failure rather than ending the run. */
export async function forEachModel(models: string[], each: (model: string) => Promise<void>): Promise<void> {
  for (const model of models) {
    process.stderr.write(`--- ${model} ---\n`);
    try {
      await each(model);
    } catch (e) {
      const error = e instanceof Error ? e.message : String(e);
      process.stderr.write(`  ERROR: ${error}\n`);
      current!.errors.push({ model, error });
    }
  }
}

const SCRIPTS = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', 'scripts');
function shell(script: string): void {
  const r = spawnSync('bash', [resolve(SCRIPTS, script)], { stdio: 'inherit' });
  if (r.status !== 0) throw new Error(`${script} exited ${r.status}`);
}

/** Models from --models "a b c" (or comma-separated); the fallback is the runner's list. */
export function modelsArg(fallbackEnv: string): string[] {
  const i = process.argv.indexOf('--models');
  const raw = i > 0 ? process.argv[i + 1] : process.env[fallbackEnv];
  const models = (raw ?? '').split(/[,\s]+/).filter(Boolean);
  if (models.length === 0) throw new Error(`no models: pass --models "…" or set ${fallbackEnv}`);
  return models;
}

/** The value after --name on the command line. */
export function arg(name: string): string | undefined {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : undefined;
}

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e));

/** Run a script from cicd/scripts; on failure, log it under `label` and return its message. */
function runScript(script: string, label: string): string | undefined {
  try {
    shell(script);
    return undefined;
  } catch (e) {
    const error = message(e);
    process.stderr.write(`${label}: ${error}\n`);
    return error;
  }
}

/**
 * Yield the GPU and run the test's body; the message of what failed, if anything.
 * The yield is inside the try: it stops the host's own server before it starts the
 * one under test, so a yield that fails halfway must still be restored -- which
 * runTest does, after the judge.
 */
async function runBody(body: () => Promise<void>): Promise<string | undefined> {
  try {
    shell('gpu-yield.sh');
    await body();
    return undefined;
  } catch (e) {
    const error = message(e);
    process.stderr.write(`RUN ERROR: ${error}\n`);
    return error;
  }
}

/**
 * Judge every reply the run recorded and set its pass. A reply the script check
 * failed is not sent -- it fails anyway, and a judge asked to quote a loop loops with it.
 */
async function judgeAll(run: Run, judgeError: string | undefined): Promise<void> {
  for (const r of run.results) {
    if (!r.checks.content.pass) {
      r.judge = { verdict: 'not-judged', reason: `not judged: ${r.checks.content.reason}` };
    } else if (judgeError) {
      r.judge = { verdict: 'abstain', reason: `the judge did not start: ${judgeError}` };
    } else if (r.judgeName === 'grounded' && !r.groundedOn) {
      r.judge = { verdict: 'abstain', reason: 'grounded judge has no tool result to check against' };
    } else {
      process.stderr.write(`  [judge] ${r.model} (${r.prompt})...\n`);
      r.judge = await judge(run.templates.get(r)!, readable(r.reply), r.groundedOn);
    }
    r.pass = Object.values(r.checks).every((c) => c.pass) && r.judge.verdict === r.judgePass;
  }
}

interface Tally { models: number; judged: number; abstained: number; notJudged: number; failed: number; empty: boolean }

/** The run's counts, after every reply was judged. */
function tally(run: Run): Tally {
  return {
    models: new Set([...run.results.map((r) => r.model), ...run.errors.map((e) => e.model)]).size,
    judged: run.results.filter((r) => r.judge.verdict === 'yes' || r.judge.verdict === 'no').length,
    abstained: run.results.filter((r) => r.judge.verdict === 'abstain').length,
    notJudged: run.results.filter((r) => r.judge.verdict === 'not-judged').length,
    failed: run.results.filter((r) => !r.pass).length + run.errors.length,
    empty: run.results.length === 0,
  };
}

interface RunErrors { bodyError?: string; judgeError?: string; restoreError?: string }

/** The run's markdown report: the counts, then one row per reply and per failed model. */
function render(run: Run, t: Tally, { bodyError, judgeError, restoreError }: RunErrors): string {
  return [
    `## ${run.test}`,
    '',
    `**${t.models} model(s), ${run.results.length} reply(s), ${t.judged} judged, ${t.abstained} abstained, ${t.notJudged} failed the check, ${t.failed} failed**` +
      (t.empty ? ' — no reply was recorded, so nothing was tested' : ''),
    '',
    '| Model | Prompt | Checks | Judge | Pass | Prefill tok/s | Decode tok/s | In / out tok | More | Reply |',
    '|---|---|---|---|---|---|---|---|---|---|',
    ...run.results.map((r) => {
      const checks = Object.entries(r.checks).map(([k, v]) => `${k}: ${v.pass ? 'ok' : v.reason}`).join('; ');
      const text = readable(r.reply).replace(/\s+/g, ' ').replace(/\|/g, '\\|').slice(0, 80);
      const { inTokens, outTokens, prefillTps, decodeTps, ...more } = r.metrics;
      const extra = Object.entries(more).map(([k, v]) => `${k}=${v}`).join(' ');
      return `| ${r.model} | ${r.prompt} | ${checks} | ${r.judge.reason} | ${r.pass ? 'PASS' : 'FAIL'} | ${prefillTps} | ${decodeTps} | ${inTokens} / ${outTokens} | ${extra} | ${text} |`;
    }),
    ...run.errors.map((e) => `| ${e.model} | — | error: ${e.error.replace(/\|/g, '\\|').slice(0, 120)} | — | FAIL | — | — | — | — | — |`),
    ...(bodyError ? ['', `Run error: ${bodyError}`] : []),
    ...(judgeError ? ['', `Judge server failed: ${judgeError}`] : []),
    ...(restoreError ? ['', `GPU restore failed: ${restoreError}`] : []),
    '',
  ].join('\n');
}

export async function runTest(test: string, body: () => Promise<void>): Promise<never> {
  current = { test, results: [], templates: new Map(), errors: [] };
  const run = current;
  const bodyError = await runBody(body);
  let judgeError: string | undefined;
  let restoreError: string | undefined;
  try {
    // A judge that will not start abstains on every reply, so the run fails at once
    // instead of waiting out a timeout per question.
    judgeError = runScript('judge-up.sh', 'JUDGE ERROR');
    await judgeAll(run, judgeError);
  } finally {
    closeJudge();
    // A failed judge-down or restore must not throw away a run's verdicts: record
    // it, report as usual, and fail the run. The workflows run both again in an
    // always() step, which also covers a job that was cancelled or timed out.
    const downError = runScript('judge-down.sh', 'JUDGE ERROR');
    judgeError ??= downError;
    restoreError = runScript('gpu-restore.sh', 'RESTORE ERROR');
  }

  const t = tally(run);
  const md = render(run, t, { bodyError, judgeError, restoreError });
  process.stdout.write(md + '\n');
  if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, md + '\n');

  const out = arg('output');
  if (out) {
    mkdirSync(dirname(resolve(out)), { recursive: true });
    writeFileSync(out, JSON.stringify({ test, models: t.models, judged: t.judged, abstained: t.abstained, notJudged: t.notJudged, failed: t.failed, results: run.results, errors: run.errors, bodyError, judgeError, restoreError }, null, 2));
  }
  process.exit(t.failed > 0 || t.empty || bodyError || judgeError || restoreError ? 1 : 0);
}
