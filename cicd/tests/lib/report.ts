/**
 * A test's report (#542): what a judged run and the launches test report -- the
 * markdown table, the JSON and the exit code -- and where it goes: the markdown to
 * stdout and to the GitHub job summary, the JSON to the file --output names.
 */
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { arg } from './args.js';
import { config } from './config.js';
import { readable } from './check.js';
import type { PipelineExtras, Run, RunErrors, Tally } from './run.js';
import type { Grading } from './graders.js';

/** One model's run of one eval case (#707): its grading, or the error that stopped it. */
export interface EvalRow { model: string; case: string; grading?: Grading; error?: string }

/** What can fail an eval run besides a grader: TestLink before any model, the run itself, the GPU restore. */
export interface EvalErrors { precondition?: string; bodyError?: string; restoreError?: string }

/** One model's row in the launches report. */
export interface LaunchRow { model: string; measured?: number; baseline?: number; verdict: string; pass: boolean }

/** What a test reports: its markdown, its JSON, and the code the script exits with. */
export interface Report { md: string; json: object; exitCode: number }

/** A test fails when anything failed, an error was recorded, or nothing ran. */
const exitCode = (failed: number, ran: number, ...errors: (string | undefined)[]): number =>
  failed > 0 || ran === 0 || errors.some(Boolean) ? 1 : 0;

export function publish({ md, json }: Report): void {
  process.stdout.write(md + '\n');
  if (config.stepSummary) appendFileSync(config.stepSummary, md + '\n');
  const out = arg('output');
  if (out) {
    mkdirSync(dirname(resolve(out)), { recursive: true });
    writeFileSync(out, JSON.stringify(json, null, 2));
  }
}

/** A judged run's report; its table has the counts, then one row per reply and per failed model. */
export function runReport(run: Run, t: Tally, { bodyError, judgeError, restoreError }: RunErrors): Report {
  const md = [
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
  return {
    md,
    json: {
      test: run.test, models: t.models, judged: t.judged, abstained: t.abstained, notJudged: t.notJudged, failed: t.failed,
      results: run.results, errors: run.errors, bodyError, judgeError, restoreError,
    },
    exitCode: exitCode(t.failed, run.results.length, bodyError, judgeError, restoreError),
  };
}

/** The launches report; its table has the counts, then one row per model. */
export function launchesReport(rows: LaunchRow[]): Report {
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
  return { md, json: { test: 'launches', failed, results: rows }, exitCode: exitCode(failed, rows.length) };
}

/** The mcp-eval report (#707); its table has the counts, then one row per model and case with the checks it failed. */
export function evalReport(rows: EvalRow[], { precondition, bodyError, restoreError }: EvalErrors): Report {
  const failed = rows.filter((r) => r.error || !r.grading || r.grading.summary.pass_rate < 1).length;
  const cell = (s: string) => s.replace(/\s+/g, ' ').replace(/\|/g, '\\|').slice(0, 200);
  const md = [
    '## mcp-eval',
    '',
    `**${new Set(rows.map((r) => r.model)).size} model(s), ${rows.length} case run(s), ${failed} failed**`,
    '',
    '| Model | Case | Passed | Failed checks |',
    '|---|---|---|---|',
    ...rows.map((r) => {
      if (r.error || !r.grading) return `| ${r.model} | ${r.case} | — | error: ${cell(r.error ?? 'not graded')} |`;
      const { passed, total } = r.grading.summary;
      const misses = r.grading.expectations.filter((e) => !e.passed).map((e) => `${e.id}: ${e.evidence}`).join('; ');
      return `| ${r.model} | ${r.case} | ${passed}/${total} | ${cell(misses) || '—'} |`;
    }),
    ...(precondition ? ['', `TestLink did not answer, so no model ran: ${precondition}`] : []),
    ...(bodyError ? ['', `Run error: ${bodyError}`] : []),
    ...(restoreError ? ['', `GPU restore failed: ${restoreError}`] : []),
    '',
  ].join('\n');
  return {
    md,
    json: { test: 'mcp-eval', failed, results: rows, precondition, bodyError, restoreError },
    exitCode: exitCode(failed, rows.length, precondition, bodyError, restoreError),
  };
}

/**
 * Combined report for the model-first pipeline (#721): renders whichever stage
 * tables ran and emits a #726-ready per-model JSON structure alongside raw rows.
 */
export function pipelineReport(run: Run, t: Tally, extras: PipelineExtras, errors: RunErrors): Report {
  const sections: string[] = [];
  const hasJudged = run.results.length > 0 || run.errors.length > 0;
  const hasLaunches = extras.launchRows.length > 0;
  const hasEval = extras.evalRows.length > 0 || Boolean(extras.mcpPrecondition);

  if (hasJudged) sections.push(runReport(run, t, errors).md);
  if (hasLaunches) sections.push(launchesReport(extras.launchRows).md);
  if (hasEval) sections.push(evalReport(extras.evalRows, { precondition: extras.mcpPrecondition }).md);

  const launchFailed = extras.launchRows.filter((r) => !r.pass).length;
  const evalFailed = extras.evalRows.filter((r) => r.error || !r.grading || r.grading.summary.pass_rate < 1).length;
  const totalFailed = t.failed + launchFailed + evalFailed;
  const totalRan = run.results.length + extras.launchRows.length + extras.evalRows.length;

  const modelNames = Array.from(new Set([
    ...run.results.map((r) => r.model),
    ...run.errors.map((e) => e.model),
    ...extras.launchRows.map((r) => r.model),
    ...extras.evalRows.map((r) => r.model),
  ]));

  const byModel = Object.fromEntries(modelNames.map((model) => {
    const replies = run.results.filter((r) => r.model === model);
    const shortTp = replies.find((r) => r.prompt === 'speech-rewrite');
    const longTp = replies.find((r) => r.prompt === 'farewell-summary');
    const long64kTp = replies.find((r) => r.prompt === 'farewell-summary-64k');
    const inferReplies = replies.filter(
      (r) => r.prompt !== 'speech-rewrite' && r.prompt !== 'farewell-summary' && r.prompt !== 'farewell-summary-64k',
    );
    const launch = extras.launchRows.find((r) => r.model === model);
    const evals = extras.evalRows.filter((r) => r.model === model);
    const modelErrors = run.errors.filter((e) => e.model === model).map((e) => e.error);
    return [model, {
      ...(inferReplies.length ? { infer: { pass: inferReplies.every((r) => r.pass), replies: inferReplies } } : {}),
      ...(launch ? { launches: launch } : {}),
      ...(shortTp || longTp || long64kTp
        ? { throughput: { ...(shortTp ? { short: shortTp } : {}), ...(longTp ? { long8k: longTp } : {}), ...(long64kTp ? { long64k: long64kTp } : {}) } }
        : {}),
      ...(evals.length ? { mcp: { pass: evals.every((r) => !r.error && r.grading?.summary.pass_rate === 1), cases: evals } } : {}),
      ...(modelErrors.length ? { errors: modelErrors } : {}),
    }];
  }));

  const header = [
    `# ${run.test}`,
    '',
    `**scope=${extras.scope}${extras.tags.length ? ` tag=${extras.tags.join(',')}` : ''} checks=${extras.checks.join(',')} — ${modelNames.length} model(s), ${totalFailed} failed**`,
    '',
  ].join('\n');

  const md = header + (sections.length ? sections.join('\n') : '_No checks ran._\n');
  return {
    md,
    json: {
      test: run.test,
      scope: extras.scope,
      tags: extras.tags,
      checks: extras.checks,
      models: modelNames.length,
      failed: totalFailed,
      judged: t.judged,
      abstained: t.abstained,
      notJudged: t.notJudged,
      byModel,
      results: run.results,
      launches: extras.launchRows,
      mcp: extras.evalRows,
      errors: run.errors,
      mcpPrecondition: extras.mcpPrecondition,
      ...errors,
    },
    exitCode: exitCode(totalFailed, totalRan, extras.mcpPrecondition, errors.bodyError, errors.judgeError, errors.restoreError),
  };
}
