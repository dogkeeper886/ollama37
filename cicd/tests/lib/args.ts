/**
 * A test script's command line (#542): the value after a flag, whether a flag is set, the model list, and
 * the Ollama options that --num-ctx and --num-batch set.
 */
import { config } from './config.js';
import { loadCatalog, modelIdentifiers, selectModels, type Catalog, type CatalogSetName } from './catalog.js';

export type CheckStage = 'infer' | 'throughput' | 'throughput-8k' | 'throughput-64k' | 'launches' | 'mcp';
export type ScopeName = CatalogSetName | 'active' | 'all';

const ALL_STAGES: CheckStage[] = ['infer', 'throughput', 'throughput-8k', 'launches', 'mcp'];
const VALID_STAGES: CheckStage[] = ['infer', 'throughput', 'throughput-8k', 'throughput-64k', 'launches', 'mcp'];
const VALID_SCOPES: ScopeName[] = ['core', 'coverage', 'active', 'throughput', 'mcp', 'moe-64k', 'retired', 'all'];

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

/** --scope <core|coverage|active|throughput|mcp|all>; default "active". */
export function scopeArg(): ScopeName {
  const raw = arg('scope') ?? 'active';
  if (!VALID_SCOPES.includes(raw as ScopeName)) {
    throw new Error(`--scope must be one of ${VALID_SCOPES.join(', ')}, got "${raw}"`);
  }
  return raw as ScopeName;
}

/** --tag code1,code2 (comma-separated catalog tag codes); empty when absent. */
export function tagsArg(catalog: Catalog = loadCatalog()): string[] {
  const raw = arg('tag');
  if (!raw) return [];
  const tags = raw.split(/[,\s]+/).filter(Boolean);
  for (const t of tags) {
    if (!catalog.tags.has(t)) throw new Error(`--tag unknown tag "${t}" (not in ${config.catalogFile})`);
  }
  return tags;
}

export type ChecksSpec = { mode: 'auto' } | { mode: 'explicit'; stages: CheckStage[] };

/**
 * --checks <infer,throughput,throughput-8k,throughput-64k,launches,mcp | all | auto>.
 * Default: "infer" (safe on any host without TestLink or GGML_CUDA_LAUNCH_COUNT).
 */
export function checksArg(): ChecksSpec {
  const raw = arg('checks') ?? 'infer';
  if (raw === 'auto') return { mode: 'auto' };
  if (raw === 'all') return { mode: 'explicit', stages: [...ALL_STAGES] };
  const parts = raw.split(/[,\s]+/).filter(Boolean);
  if (parts.length === 0) throw new Error('--checks must name at least one stage');
  const seen = new Set<CheckStage>();
  for (const p of parts) {
    if (!VALID_STAGES.includes(p as CheckStage)) {
      throw new Error(`--checks must be a list of ${VALID_STAGES.join(', ')}, "all", or "auto", got "${p}"`);
    }
    seen.add(p as CheckStage);
  }
  return { mode: 'explicit', stages: VALID_STAGES.filter((s) => seen.has(s)) };
}

export interface PipelineStep {
  model: string;
  stages: CheckStage[];
}

/** Resolve the models and per-model stages for pipeline.ts from CLI flags and catalog. */
export function resolvePipelinePlan(catalog: Catalog = loadCatalog()): { scope: string; tags: string[]; steps: PipelineStep[] } {
  const checks = checksArg();
  const tags = tagsArg(catalog);
  const explicitModels = arg('models');
  let scope: string;
  let models: string[];

  if (explicitModels) {
    scope = 'explicit';
    models = explicitModels.split(/[,\s]+/).filter(Boolean);
  } else {
    const s = scopeArg();
    scope = s;
    const set: CatalogSetName | 'active' = s === 'all' ? 'active' : s;
    models = selectModels({ set, anyTag: tags.length ? tags : undefined, catalog }).map((m) => m.identifier);
  }
  if (models.length === 0) {
    throw new Error(`no models matched (scope=${scope}${tags.length ? `, tag=${tags.join(',')}` : ''})`);
  }

  const tpSet = new Set(catalog.sets.throughput.map((m) => m.identifier));
  const mcpSet = new Set(catalog.sets.mcp.map((m) => m.identifier));
  const steps: PipelineStep[] = models.map((model) => {
    if (checks.mode === 'explicit') return { model, stages: checks.stages };
    if (scope === 'moe-64k') return { model, stages: ['throughput-64k'] };
    const stages: CheckStage[] = ['infer'];
    if (tpSet.has(model)) stages.push('throughput');
    if (mcpSet.has(model)) stages.push('mcp');
    return { model, stages };
  });
  return { scope, tags, steps };
}
