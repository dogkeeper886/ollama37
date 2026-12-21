/**
 * A test script's command line (#542): the value after a flag, whether a flag is set, the model list, and
 * the Ollama options that --num-ctx and --num-batch set.
 */
import { config } from './config.js';
import { modelIdentifiers, type CatalogSetName } from './catalog.js';

const ENV_SET: Record<keyof typeof config.modelLists, CatalogSetName | 'active'> = {
  OLLAMA37_MODELS: 'active',
  OLLAMA37_THROUGHPUT_MODELS: 'throughput',
  OLLAMA37_MCP_MODELS: 'mcp',
};

/** Models from --models "a b c", the runner's .env list, or the JSON-LD catalog. */
export function modelsArg(fallbackEnv: keyof typeof config.modelLists): string[] {
  const i = process.argv.indexOf('--models');
  const raw = i > 0 ? process.argv[i + 1] : config.modelLists[fallbackEnv];
  const models = (raw ?? '').split(/[,\s]+/).filter(Boolean);
  if (models.length > 0) return models;
  const fromCatalog = modelIdentifiers({ set: ENV_SET[fallbackEnv] });
  if (fromCatalog.length === 0) throw new Error(`no models: pass --models "…", set ${fallbackEnv}, or check ${config.catalogFile}`);
  return fromCatalog;
}

/** The value after --name on the command line. */
export function arg(name: string): string | undefined {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : undefined;
}

/** Whether --name is on the command line. */
export const flag = (name: string): boolean => process.argv.includes(`--${name}`);

/** The positive integer after --name, or undefined when the flag is absent; anything else throws. */
export function intArg(name: string): number | undefined {
  const v = arg(name);
  if (v === undefined) return undefined;
  if (!/^[1-9][0-9]*$/.test(v)) throw new Error(`--${name} must be a positive integer, got "${v}"`);
  return Number(v);
}

/** The options that size a model's window and compute graph: each only when it is set. */
export const sizeOptions = (numCtx?: number, numBatch?: number) =>
  ({ ...(numCtx ? { num_ctx: numCtx } : {}), ...(numBatch ? { num_batch: numBatch } : {}) });
