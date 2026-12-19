/**
 * A test run, start to finish (#542).
 *
 *   runTest('models', body)
 *     ├─ yield GPU          cicd/scripts/gpu-yield.sh
 *     ├─ body(run): generate(run, model, name) → reply → check → recorded
 *     ├─ start the judge    cicd/scripts/judge-up.sh
 *     ├─ judge every recorded reply
 *     ├─ remove the judge   cicd/scripts/judge-down.sh
 *     ├─ restore GPU        cicd/scripts/gpu-restore.sh
 *     └─ report + exit      "N models, N judged, K failed"
 *
 * The judge runs on its own server, the digest-pinned JUDGE_IMAGE started by
 * judge-up.sh, so no build moves it; the GPU goes back to the host's own server
 * only after the last verdict (#597). A test cannot skip it: generate() records
 * into the run it is given, only runTest makes a run, and runTest judges every
 * record before it reports. The run fails
 * on a failed check, a "no", an abstain, a model that errored, or a run that
 * recorded no reply at all -- "0 failed" means every reply was checked and judged.
 */
import { spawnSync } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { readable, type Reply, type Verdict } from './check.js';
import { judge, closeJudge, type Judgment } from './judge.js';
import { publish } from './report.js';

/** The checks a reply can carry: `content`, which generate() runs, and those a test adds. */
export type CheckName = 'content' | 'toolCall' | 'resident' | 'dies' | 'window' | 'gpu';

/** What a reply cost, and what else its test measured. */
export interface Metrics {
  inTokens: number;
  outTokens: number;
  prefillTps: number;
  decodeTps: number;
  /** converse(): its tool rounds, the largest round's prompt, and whether a round filled the window. */
  rounds?: number;
  maxPrompt?: number;
  saturated?: boolean;
  /** models.ts: whether the model was on the server or had to be pulled. */
  model?: 'present' | 'pulled';
  /** throughput.ts: the share of the model on the GPU, and its VRAM per die. */
  gpuPct?: number;
  vramMib?: string;
}

export interface Result<M extends Metrics = Metrics> {
  model: string;
  prompt: string;
  judgeName: string;
  /** The judge's answer that passes the reply (prompts.yaml). */
  judgePass: 'yes' | 'no';
  reply: Reply;
  /** `content` is the script check generate() ran; a test may add its own (never remove). */
  checks: { content: Verdict } & { [K in Exclude<CheckName, 'content'>]?: Verdict };
  metrics: M;
  /** What the reply must rest on, for a grounded judge: the tool result the model was given. */
  groundedOn?: string;
  /** `not-judged`: the script check already failed it, so it was never sent. Never passes. */
  judge: Judgment | { verdict: 'pending' | 'not-judged'; reason: string };
  pass: boolean;
}

type Recorded<M extends Metrics> = Omit<Result<M>, 'checks' | 'judge' | 'pass'> & { judgeTemplate: string; check: Verdict };

/**
 * One test run: the replies it recorded for the judge, and the models that failed.
 * Exported as a type only: runTest makes the one run and hands it to the test's
 * body, so a reply can only be recorded into a run that will judge it.
 */
class Run {
  readonly results: Result[] = [];
  readonly templates = new Map<Result, string>();
  readonly errors: { model: string; error: string }[] = [];
  constructor(readonly test: string) {}

  /** Called by generate() and converse() with the reply. */
  record<M extends Metrics>(r: Recorded<M>): Result<M> {
    const { judgeTemplate, check, ...rest } = r;
    const result: Result<M> = { ...rest, checks: { content: check }, judge: { verdict: 'pending', reason: 'not judged yet' }, pass: false };
    this.results.push(result);
    this.templates.set(result, judgeTemplate);
    return result;
  }

  /** A model that threw: it fails the run. */
  fail(model: string, error: string): void {
    this.errors.push({ model, error });
  }
}
export type { Run };

/** Where forEachModel reports a model that threw: a run, or a test's own rows. */
export interface Failures { fail(model: string, error: string): void }

/** Run `each` for every model, reporting a model that throws to `failures` rather than ending the test. */
export async function forEachModel(failures: Failures, models: string[], each: (model: string) => Promise<void>): Promise<void> {
  for (const model of models) {
    process.stderr.write(`--- ${model} ---\n`);
    try {
      await each(model);
    } catch (e) {
      const error = e instanceof Error ? e.message : String(e);
      process.stderr.write(`  ERROR: ${error}\n`);
      failures.fail(model, error);
    }
  }
}

const SCRIPTS = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', 'scripts');
function shell(script: string): void {
  const r = spawnSync('bash', [resolve(SCRIPTS, script)], { stdio: 'inherit' });
  if (r.status !== 0) throw new Error(`${script} exited ${r.status}`);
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
 * The judgment of one recorded reply. A reply the script check failed is not sent --
 * it fails anyway, and a judge asked to quote a loop loops with it.
 */
async function judgment(r: Result, template: string, judgeError: string | undefined): Promise<Result['judge']> {
  if (!r.checks.content.pass) return { verdict: 'not-judged', reason: `not judged: ${r.checks.content.reason}` };
  if (judgeError) return { verdict: 'abstain', reason: `the judge did not start: ${judgeError}` };
  if (r.judgeName === 'grounded' && !r.groundedOn) return { verdict: 'abstain', reason: 'grounded judge has no tool result to check against' };
  process.stderr.write(`  [judge] ${r.model} (${r.prompt})...\n`);
  return judge(template, readable(r.reply), r.groundedOn);
}

/** Judge every reply the run recorded; a reply passes when every check passed and the judge gave the passing answer. */
async function judgeAll(run: Run, judgeError: string | undefined): Promise<void> {
  for (const r of run.results) {
    r.judge = await judgment(r, run.templates.get(r)!, judgeError);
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

/**
 * Run a test start to finish, as the diagram above shows, and return its exit code:
 * 1 when anything failed or nothing was recorded. The script exits with it.
 */
export async function runTest(test: string, body: (run: Run) => Promise<void>): Promise<number> {
  const run = new Run(test);
  const bodyError = await runBody(() => body(run));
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
  publish(render(run, t, { bodyError, judgeError, restoreError }), {
    test, models: t.models, judged: t.judged, abstained: t.abstained, notJudged: t.notJudged, failed: t.failed,
    results: run.results, errors: run.errors, bodyError, judgeError, restoreError,
  });
  return t.failed > 0 || t.empty || bodyError || judgeError || restoreError ? 1 : 0;
}
