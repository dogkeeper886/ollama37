/**
 * report-ingest: convert one or more CI JSON artifacts (pipeline.ts or standalone
 * models/throughput/launches/mcp-eval outputs) into a Schema.org JSON-LD release
 * report under cicd/reports/releases/<release>-<runner>.jsonld (#726).
 *
 *   npx tsx report-ingest.ts --release v2.4.0 [--runner sm37] [--commit SHA]
 *                            [--gpu "4x Tesla K80"] [--cuda 11.4] [--judge ornith-1.5:9b]
 *                            [--input a.json,b.json] [--dir results/]
 *                            [--output ../reports/releases/v2.4.0-sm37.jsonld]
 */
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
import { arg } from './lib/args.js';
import { config } from './lib/config.js';
import { ingestArtifacts, loadReleaseReport, RELEASES_DIR, writeReleaseReport } from './lib/release-report.js';

const release = arg('release');
if (!release) throw new Error('missing --release (e.g. --release v2.4.0)');
const runner = arg('runner') ?? 'sm37';
const commit = arg('commit') ?? execFileSync('git', ['rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim();
const out = resolve(arg('output') ?? join(RELEASES_DIR, `${release}-${runner}.jsonld`));

const inputs: string[] = [];
const rawInput = arg('input');
if (rawInput) inputs.push(...rawInput.split(',').map((s) => s.trim()).filter(Boolean));
const dir = arg('dir');
if (dir) {
  for (const f of readdirSync(dir).sort()) {
    if (f.endsWith('.json')) inputs.push(join(dir, f));
  }
}
if (inputs.length === 0) throw new Error('pass --input file1.json[,file2.json] or --dir results/');

const artifacts = inputs.map((f) => JSON.parse(readFileSync(f, 'utf8')));
const existing = existsSync(out) ? loadReleaseReport(out) : undefined;
const canaryRaw = arg('canary');
if (canaryRaw && canaryRaw !== 'pass' && canaryRaw !== 'fail') {
  throw new Error(`--canary must be "pass" or "fail", got "${canaryRaw}"`);
}
const canary = canaryRaw as 'pass' | 'fail' | undefined;
const doc = ingestArtifacts(
  artifacts,
  {
    release,
    runner,
    commit,
    gpu: arg('gpu') ?? (runner === 'sm37' ? '4x Tesla K80' : undefined),
    cuda: arg('cuda') ?? (runner === 'sm37' ? '11.4' : undefined),
    vramPerDieMib: config.dieMib,
    judge: arg('judge') ?? config.judgeModel ?? 'ornith-1.5:9b',
    ...(canary ? { canary } : {}),
  },
  existing,
);

writeReleaseReport(out, doc);
const obsCount = doc['@graph'][1].itemListElement.length;
process.stdout.write(`wrote ${out} (${obsCount} observation(s) from ${inputs.length} file(s))\n`);
