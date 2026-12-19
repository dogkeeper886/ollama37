/**
 * Where a test's report goes (#542): the markdown to stdout and to the GitHub job
 * summary, the JSON to the file --output names.
 */
import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { arg } from './args.js';

export function publish(md: string, json: object): void {
  process.stdout.write(md + '\n');
  if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, md + '\n');
  const out = arg('output');
  if (out) {
    mkdirSync(dirname(resolve(out)), { recursive: true });
    writeFileSync(out, JSON.stringify(json, null, 2));
  }
}
