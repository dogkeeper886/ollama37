/**
 * The stored launch baselines (#660): launches.json beside the test scripts, one
 * launches-per-token number per model.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const FILE = resolve(dirname(fileURLToPath(import.meta.url)), '..', 'launches.json');

/** Every stored baseline; none when the file does not exist yet. */
export const readBaselines = (): Record<string, number> => (existsSync(FILE) ? JSON.parse(readFileSync(FILE, 'utf8')) : {});

/** Store the baselines, sorted by model, so a diff shows only what changed. */
export function writeBaselines(baselines: Record<string, number>): void {
  writeFileSync(FILE, JSON.stringify(Object.fromEntries(Object.entries(baselines).sort()), null, 2) + '\n');
}
