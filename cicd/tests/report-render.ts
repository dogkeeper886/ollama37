/**
 * report-render: render an ISO/IEC/IEEE 29119-3 layered Markdown release report
 * or a single-model release trend table from cicd/reports/releases/*.jsonld (#726).
 *
 *   npx tsx report-render.ts [--release v2.4.0-sm37] [--vs v2.3.9-sm37] [--runner sm37] [--output ../reports/README.md]
 *   npx tsx report-render.ts --model qwen4:35b-a3b-q4_K_M [--runner sm37] [--dir ../reports/releases]
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { arg } from './lib/args.js';
import {
  listReleaseReports,
  loadReleaseReport,
  RELEASES_DIR,
  renderModelTrendMarkdown,
  renderReleaseMarkdown,
} from './lib/release-report.js';

const dir = arg('dir') ? resolve(arg('dir')!) : RELEASES_DIR;
const runner = arg('runner');
const model = arg('model');
const threshold = Number(arg('threshold') ?? 5);

let md: string;
if (model) {
  const files = listReleaseReports(runner, dir);
  const docs = files.map((f) => loadReleaseReport(f, dir));
  md = renderModelTrendMarkdown(model, docs);
} else {
  const release = arg('release');
  const files = listReleaseReports(runner, dir);
  const target = release ?? files[files.length - 1];
  if (!target) throw new Error(`no release reports found in ${dir} (pass --release <file>)`);
  const doc = loadReleaseReport(target, dir);
  const vs = arg('vs');
  const baseline = vs ? loadReleaseReport(vs, dir) : undefined;
  md = renderReleaseMarkdown(doc, { baseline, thresholdPct: threshold });
}

process.stdout.write(md);
const out = arg('output');
if (out) {
  mkdirSync(dirname(resolve(out)), { recursive: true });
  writeFileSync(out, md);
}
