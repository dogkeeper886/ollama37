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
import { check, replyForJudge, type PlacementKind, type Reply, type Verdict } from './check.js';
import { prompt } from './prompts.js';
import { Judge, type Judgment } from './judge.js';
import { publish, pipelineReport, runReport, type EvalRow, type LaunchRow } from './report.js';
import { errorText } from './errors.js';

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
  /** infer/throughput: share of the model on GPU, VRAM per die, and post-run placement class. */
  gpuPct?: number;
  vramMib?: string;
  placement?: PlacementKind;
}

/**
 * One recorded reply. What decides its verdict -- the reply, its prompt's judge, the
 * checks record() ran, what a grounded judge checks it against -- is read-only; a
 * test may add its own checks and metrics, and the run sets judge and pass.
 */
export interface Result<M extends Metrics = Metrics> {
  readonly model: string;
  readonly prompt: string;
  readonly judgeName: string;
  /** The judge's answer that passes the reply (prompts.yaml). */
  readonly judgePass: 'yes' | 'no';
  readonly reply: Readonly<Reply>;
  /** `content` and `toolCall` are the checks record() ran, and no one can replace them; a test may add its own. */
  checks: { readonly content: Verdict; readonly toolCall?: Verdict } & { [K in Exclude<CheckName, 'content' | 'toolCall'>]?: Verdict };
  metrics: M;
  /** What the reply must rest on, for a grounded judge: the tool result the model was given. */
  readonly groundedOn?: string;
  /** `not-judged`: the script check already failed it, so it was never sent. Never passes. */
  judge: Judgment | { verdict: 'pending' | 'not-judged'; reason: string };
  pass: boolean;
}

/**
 * One test run: the replies it recorded for the judge, and the models that failed.
 * Exported as a type only: runTest makes the one run and hands it to the test's
 * body, so a reply can only be recorded into a run that will judge it.
 */
class Run {
  private readonly recorded: Result[] = [];
  private readonly failed: { model: string; error: string }[] = [];
  /** Each reply's judge question, and whether it checks the reply against a tool result. */
  private readonly questions = new Map<Result, { template: string; grounded: boolean }>();
  constructor(readonly test: string) {}

  /** The replies recorded so far: only record() adds one. */
  get results(): readonly Result[] {
    return this.recorded;
  }

  /** The models that threw: only fail() adds one. */
  get errors(): readonly { model: string; error: string }[] {
    return this.failed;
  }

  /** The judge question a recorded reply goes to. */
  question(r: Result): { template: string; grounded: boolean } {
    return this.questions.get(r)!;
  }

  /**
   * Called by generate() and converse() with the reply to the prompt called `name`.
   * The prompt, its judge and the reply's script check come from prompts.yaml and
   * check(), never from the caller; a conversation adds its tool-call check and the
   * tool results a grounded judge checks the reply against.
   */
  record<M extends Metrics>(model: string, name: string, reply: Reply, metrics: M, more: { toolCall?: Verdict; groundedOn?: string } = {}): Result<M> {
    const p = prompt(name);
    const result: Result<M> = {
      model,
      prompt: name,
      judgeName: p.judgeName,
      judgePass: p.judgePass,
      reply,
      metrics,
      checks: { content: check(reply, p.expect, p.reject), ...(more.toolCall ? { toolCall: more.toolCall } : {}) },
      judge: { verdict: 'pending', reason: 'not judged yet' },
      pass: false,
      ...(more.groundedOn !== undefined ? { groundedOn: more.groundedOn } : {}),
    };
    this.recorded.push(result);
    this.questions.set(result, { template: p.judge, grounded: p.grounded });
    return result;
  }

  /** A model that threw: it fails the run. */
  fail(model: string, error: string): void {
    this.failed.push({ model, error });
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
      const error = errorText(e);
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

/** Run a script from cicd/scripts; on failure, log it under `label` and return its message. */
function runScript(script: string, label: string): string | undefined {
  try {
    shell(script);
    return undefined;
  } catch (e) {
    const error = errorText(e);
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
    const error = errorText(e);
    process.stderr.write(`RUN ERROR: ${error}\n`);
    return error;
  }
}

/**
 * The judgment of one recorded reply. A reply the script check failed is not sent --
 * it fails anyway, and a judge asked to quote a loop loops with it.
 */
async function judgment(judge: Judge, r: Result, question: { template: string; grounded: boolean }, judgeError: string | undefined): Promise<Result['judge']> {
  if (!r.checks.content.pass) return { verdict: 'not-judged', reason: `not judged: ${r.checks.content.reason}` };
  if (judgeError) return { verdict: 'abstain', reason: `the judge did not start: ${judgeError}` };
  if (question.grounded && !r.groundedOn) return { verdict: 'abstain', reason: 'grounded judge has no tool result to check against' };
  process.stderr.write(`  [judge] ${r.model} (${r.prompt})...\n`);
  const text = replyForJudge(r.reply);
  const first = await judge.ask(question.template, text, r.groundedOn);
  // Clipped thinking-only replies (num_predict hit before an answer) occasionally draw a
  // stochastic false-yes from the judge (#804). Confirm an unexpected failing verdict with
  // 2 additional fresh sessions (2-of-3 majority) while keeping normal replies single-pass.
  const clippedThinking = !r.reply.response.trim() && r.reply.doneReason === 'length';
  if (clippedThinking && r.judgePass === 'no' && first.verdict === 'yes') {
    process.stderr.write(`  [judge] ${r.model} (${r.prompt}) clipped thinking drew 'yes' — confirming (2-of-3)...\n`);
    const second = await judge.ask(question.template, text, r.groundedOn);
    const third = await judge.ask(question.template, text, r.groundedOn);
    const votes = [first, second, third];
    const noCount = votes.filter((v) => v.verdict === 'no').length;
    if (noCount >= 2) {
      const winner = votes.find((v) => v.verdict === 'no')!;
      return { verdict: 'no', reason: `judge said no (${noCount}/3 majority)`, thinking: winner.thinking };
    }
    const yesCount = votes.filter((v) => v.verdict === 'yes').length;
    return { verdict: first.verdict, reason: `judge said ${first.verdict} (${yesCount}/3 yes)`, thinking: first.thinking };
  }
  return first;
}

/** Judge every reply the run recorded; a reply passes when every check passed and the judge gave the passing answer. */
async function judgeAll(judge: Judge, run: Run, judgeError: string | undefined): Promise<void> {
  for (const r of run.results) {
    r.judge = await judgment(judge, r, run.question(r), judgeError);
    r.pass = Object.values(r.checks).every((c) => c.pass) && r.judge.verdict === r.judgePass;
  }
}

export interface Tally { models: number; judged: number; abstained: number; notJudged: number; failed: number; empty: boolean }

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

export interface RunErrors { bodyError?: string; judgeError?: string; restoreError?: string }

/**
 * Run a test start to finish, as the diagram above shows, and return its exit code:
 * 1 when anything failed or nothing was recorded. The script exits with it.
 */
/**
 * For a test with no judge (mcp-eval.ts, #707): yield the GPU, run the body, give
 * the GPU back. Errors come back rather than throw, so the report still goes out.
 */
export async function withYieldedGpu(body: () => Promise<void>): Promise<{ bodyError?: string; restoreError?: string }> {
  const bodyError = await runBody(body);
  const restoreError = runScript('gpu-restore.sh', 'RESTORE ERROR');
  return { bodyError, restoreError };
}

export async function runTest(test: string, body: (run: Run) => Promise<void>): Promise<number> {
  const run = new Run(test);
  const judge = new Judge();
  const bodyError = await runBody(() => body(run));
  let judgeError: string | undefined;
  let restoreError: string | undefined;
  try {
    // A judge that will not start abstains on every reply, so the run fails at once
    // instead of waiting out a timeout per question.
    judgeError = runScript('judge-up.sh', 'JUDGE ERROR');
    await judgeAll(judge, run, judgeError);
  } finally {
    judge.close();
    // A failed judge-down or restore must not throw away a run's verdicts: record
    // it, report as usual, and fail the run. The workflows run both again in an
    // always() step, which also covers a job that was cancelled or timed out.
    const downError = runScript('judge-down.sh', 'JUDGE ERROR');
    judgeError ??= downError;
    restoreError = runScript('gpu-restore.sh', 'RESTORE ERROR');
  }

  const report = runReport(run, tally(run), { bodyError, judgeError, restoreError });
  publish(report);
  return report.exitCode;
}

export interface PipelineExtras {
  scope: string;
  tags: string[];
  checks: string[];
  launchRows: LaunchRow[];
  evalRows: EvalRow[];
  mcpPrecondition?: string;
}

/**
 * Run a composite model-first pipeline (#721): yields the GPU once, runs every
 * model's checks in `body`, starts the judge once only when replies were recorded,
 * restores the GPU, and publishes one combined report.
 */
export async function runPipeline(
  test: string,
  meta: { scope: string; tags: string[]; checks: string[]; skipGpu?: boolean },
  body: (run: Run, extras: PipelineExtras) => Promise<void>,
): Promise<number> {
  const run = new Run(test);
  const extras: PipelineExtras = { scope: meta.scope, tags: meta.tags, checks: meta.checks, launchRows: [], evalRows: [] };
  const bodyError = meta.skipGpu ? undefined : await runBody(() => body(run, extras));
  let judgeError: string | undefined;
  let restoreError: string | undefined;
  if (!meta.skipGpu) {
    if (run.results.length > 0) {
      const judge = new Judge();
      try {
        judgeError = runScript('judge-up.sh', 'JUDGE ERROR');
        await judgeAll(judge, run, judgeError);
      } finally {
        judge.close();
        const downError = runScript('judge-down.sh', 'JUDGE ERROR');
        judgeError ??= downError;
        restoreError = runScript('gpu-restore.sh', 'RESTORE ERROR');
      }
    } else {
      restoreError = runScript('gpu-restore.sh', 'RESTORE ERROR');
    }
  } else {
    await body(run, extras);
  }

  const report = pipelineReport(run, tally(run), extras, { bodyError, judgeError, restoreError });
  publish(report);
  return report.exitCode;
}
