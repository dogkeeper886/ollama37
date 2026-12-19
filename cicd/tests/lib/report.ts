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
import type { Run, RunErrors, Tally } from './run.js';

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
