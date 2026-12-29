/**
 * Single source-of-truth model catalog (#723): reads cicd/models.jsonld
 * (Schema.org JSON-LD @graph) and resolves controlled tags, model entries,
 * named sets (core, coverage, throughput, mcp, retired), and hardware VRAM filters.
 */
import { readFileSync } from 'node:fs';
import { config } from './config.js';

export type CatalogSetName = 'core' | 'coverage' | 'throughput' | 'mcp' | 'moe-64k' | 'retired';

export interface CatalogTag {
  id: string;
  code: string;
  name: string;
}

export interface CatalogModel {
  id: string;
  identifier: string;
  name: string;
  fileSize: string;
  memoryRequirements: string;
  memoryGib: number;
  tags: string[];
  description?: string;
}

export interface Catalog {
  tags: Map<string, CatalogTag>;
  models: CatalogModel[];
  byIdentifier: Map<string, CatalogModel>;
  sets: Record<CatalogSetName, CatalogModel[]>;
}

interface Ref {
  '@id': string;
}

interface RawNode {
  '@id'?: string;
  '@type'?: string;
  termCode?: string;
  name?: string;
  identifier?: string;
  fileSize?: string;
  memoryRequirements?: string;
  description?: string;
  inDefinedTermSet?: Ref;
  about?: Ref[];
  itemListElement?: (RawNode | Ref)[];
}

const REQUIRED_SETS: CatalogSetName[] = ['core', 'coverage', 'throughput', 'mcp', 'moe-64k', 'retired'];
const MEM_RE = /^([0-9]+(?:\.[0-9]+)?)\s*GiB$/;

/** Parse a Schema.org memoryRequirements value like "12 GiB" into GiB. */
export function parseGib(value: string): number {
  const m = MEM_RE.exec(value.trim());
  if (!m) throw new Error(`catalog: invalid memoryRequirements "${value}" (expected "<N> GiB")`);
  return Number(m[1]);
}

let cached: { file: string; catalog: Catalog } | undefined;

/** Load and validate the Schema.org JSON-LD catalog (cached per file path). */
export function loadCatalog(file: string = config.catalogFile): Catalog {
  if (cached && cached.file === file) return cached.catalog;
  const doc = JSON.parse(readFileSync(file, 'utf8')) as { '@context'?: unknown; '@graph'?: RawNode[] };
  if (doc['@context'] !== 'https://schema.org' || !Array.isArray(doc['@graph'])) {
    throw new Error(`catalog: ${file} must have @context "https://schema.org" and @graph array`);
  }

  const tagsById = new Map<string, CatalogTag>();
  const tagsByCode = new Map<string, CatalogTag>();
  let rawModels: RawNode[] | undefined;
  const rawSets = new Map<string, Ref[]>();

  for (const node of doc['@graph']) {
    if (node['@type'] === 'DefinedTerm' && node['@id'] && node.termCode) {
      const tag: CatalogTag = { id: node['@id'], code: node.termCode, name: node.name ?? node.termCode };
      if (tagsById.has(tag.id) || tagsByCode.has(tag.code)) {
        throw new Error(`catalog: duplicate tag ${tag.id} (${tag.code})`);
      }
      tagsById.set(tag.id, tag);
      tagsByCode.set(tag.code, tag);
    } else if (node['@id'] === '#models' && node['@type'] === 'ItemList' && Array.isArray(node.itemListElement)) {
      rawModels = node.itemListElement as RawNode[];
    } else if (node['@id']?.startsWith('#set/') && node['@type'] === 'ItemList' && Array.isArray(node.itemListElement)) {
      rawSets.set(node['@id'].slice('#set/'.length), node.itemListElement as Ref[]);
    }
  }

  if (!rawModels) throw new Error(`catalog: ${file} is missing #models ItemList`);

  const modelsById = new Map<string, CatalogModel>();
  const byIdentifier = new Map<string, CatalogModel>();
  const models: CatalogModel[] = [];

  for (const raw of rawModels) {
    if (raw['@type'] !== 'SoftwareApplication' || !raw['@id'] || !raw.identifier || !raw.fileSize || !raw.memoryRequirements) {
      throw new Error(`catalog: incomplete model entry ${raw['@id'] ?? raw.identifier ?? '(unknown)'}`);
    }
    const tags = (raw.about ?? []).map((ref) => {
      const tag = tagsById.get(ref['@id']);
      if (!tag) throw new Error(`catalog: model ${raw.identifier} references unknown tag ${ref['@id']}`);
      return tag.code;
    });
    const model: CatalogModel = {
      id: raw['@id'],
      identifier: raw.identifier,
      name: raw.name ?? raw.identifier,
      fileSize: raw.fileSize,
      memoryRequirements: raw.memoryRequirements,
      memoryGib: parseGib(raw.memoryRequirements),
      tags,
      ...(raw.description ? { description: raw.description } : {}),
    };
    if (modelsById.has(model.id) || byIdentifier.has(model.identifier)) {
      throw new Error(`catalog: duplicate model ${model.id} (${model.identifier})`);
    }
    modelsById.set(model.id, model);
    byIdentifier.set(model.identifier, model);
    models.push(model);
  }

  const sets = {} as Record<CatalogSetName, CatalogModel[]>;
  for (const name of REQUIRED_SETS) {
    const refs = rawSets.get(name);
    if (!refs) throw new Error(`catalog: ${file} is missing #set/${name} ItemList`);
    sets[name] = refs.map((ref) => {
      const model = modelsById.get(ref['@id']);
      if (!model) throw new Error(`catalog: #set/${name} references unknown model ${ref['@id']}`);
      return model;
    });
  }

  const catalog: Catalog = { tags: tagsByCode, models, byIdentifier, sets };
  cached = { file, catalog };
  return catalog;
}

export interface SelectOptions {
  /** Named set, or "active" for core union coverage. Defaults to "active". */
  set?: CatalogSetName | 'active';
  /** Keep only models carrying every tag in this list. */
  tags?: string[];
  /** Keep only models carrying at least one tag in this list. */
  anyTag?: string[];
  /** Hardware VRAM ceiling in GiB; defaults to OLLAMA37_MAX_VRAM_GIB when set. */
  maxVramGib?: number;
  /** Pre-loaded catalog instance. */
  catalog?: Catalog;
}

/** Select models from the catalog by set, tags, and hardware VRAM budget. */
export function selectModels(opts: SelectOptions = {}): CatalogModel[] {
  const catalog = opts.catalog ?? loadCatalog();
  const set = opts.set ?? 'active';
  let list: CatalogModel[];
  if (set === 'active') {
    const seen = new Set<string>();
    list = [...catalog.sets.core, ...catalog.sets.coverage].filter((m) => {
      if (seen.has(m.id)) return false;
      seen.add(m.id);
      return true;
    });
  } else {
    list = [...catalog.sets[set]];
  }
  if (opts.tags?.length) {
    list = list.filter((m) => opts.tags!.every((t) => m.tags.includes(t)));
  }
  if (opts.anyTag?.length) {
    list = list.filter((m) => opts.anyTag!.some((t) => m.tags.includes(t)));
  }
  const budget = opts.maxVramGib ?? (set === 'moe-64k' ? undefined : config.maxVramGib);
  if (budget !== undefined) {
    list = list.filter((m) => m.memoryGib <= budget);
  }
  return list;
}

/** Convenience wrapper returning Ollama model identifiers for the given selector. */
export const modelIdentifiers = (opts: SelectOptions = {}): string[] =>
  selectModels(opts).map((m) => m.identifier);
