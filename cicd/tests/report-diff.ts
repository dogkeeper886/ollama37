/**
 * report-diff: compare two Schema.org JSON-LD release reports (or a committed
 * release against a PR candidate) and render a layered delta report (#726).
 *
 *   npx tsx report-diff.ts <base> <head> [--threshold 5] [--fail-on-regression] [--output diff.md]
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { arg, flag } from './lib/args.js';
import { diffReports, loadReleaseReport, renderDiffMarkdown } from './lib/release-report.js';

const positional: string[] = [];
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  if (argv[i].startsWith('--')) {
    if (argv[i] !== '--fail-on-regression') i++;
  } else {
    positional.push(argv[i]);
  }
}
if (positional.length < 2) throw new Error('usage: npx tsx report-diff.ts <base> <head> [--threshold 5] [--fail-on-regression]');

const threshold = Number(arg('threshold') ?? 5);
if (!Number.isFinite(threshold) || threshold < 0) throw new Error(`--threshold must be a non-negative number, got "${arg('threshold')}"`);

const base = loadReleaseReport(positional[0]);
const head = loadReleaseReport(positional[1]);
const diff = diffReports(base, head, threshold);
const md = renderDiffMarkdown(diff);

process.stdout.write(md);
const out = arg('output');
if (out) {
  mkdirSync(dirname(resolve(out)), { recursive: true });
  writeFileSync(out, md);
}

const hasProblems = diff.rows.some((r) => r.status === 'FAIL' || r.status === 'REGRESSED');
if (flag('fail-on-regression') && hasProblems) process.exit(1);
