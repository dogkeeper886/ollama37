/**
 * A test script's command line (#542): the value after a flag, and the model list.
 */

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

/** The positive integer after --name, or undefined when the flag is absent; anything else throws. */
export function intArg(name: string): number | undefined {
  const v = arg(name);
  if (v === undefined) return undefined;
  if (!/^[1-9][0-9]*$/.test(v)) throw new Error(`--${name} must be a positive integer, got "${v}"`);
  return Number(v);
}
