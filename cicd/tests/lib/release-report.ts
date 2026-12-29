/**
 * Per-release Schema.org JSON-LD test report store (#726): converts CI JSON
 * artifacts (pipeline.ts or standalone scripts) into normalized Schema.org
 * Report + Observation + QuantitativeValue + PropertyValue records linked to
 * cicd/models.jsonld, diffs releases, and renders ISO/IEC/IEEE 29119-3 Markdown.
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadCatalog, type Catalog } from './catalog.js';

export type StageTechnique =
  | 'models'
  | 'launches'
  | 'throughput:speech-rewrite'
  | 'throughput:farewell-summary'
  | 'throughput:farewell-summary-64k'
  | 'mcp-eval';

export interface PropertyValue {
  '@type': 'PropertyValue';
  name: string;
  value: string | number | boolean;
  unitText?: string;
}

export interface QuantitativeValue {
  '@type': 'QuantitativeValue';
  value: number;
  maxValue?: number;
  unitText: string;
}

export interface ObservationNode {
  '@id': string;
  '@type': 'Observation';
  observationAbout: { '@id': string };
  measurementTechnique: StageTechnique;
  observationDate: string;
  value: 'pass' | 'fail' | QuantitativeValue;
  additionalProperty?: PropertyValue[];
}

export interface ReportNode {
  '@id': '#report';
  '@type': 'Report';
  reportNumber: string;
  name: string;
  datePublished: string;
  about: {
    '@type': 'SoftwareApplication';
    name: string;
    softwareVersion: string;
    identifier: string;
  };
  additionalProperty: PropertyValue[];
  mainEntity: { '@id': '#observations' };
}

export interface ObservationListNode {
  '@id': '#observations';
  '@type': 'ItemList';
  itemListElement: ObservationNode[];
}

export interface ReleaseReportDoc {
  '@context': 'https://schema.org';
  '@graph': [ReportNode, ObservationListNode];
}

export interface ReleaseMeta {
  release: string;
  runner: string;
  commit: string;
  gpu?: string;
  cuda?: string;
  vramPerDieMib?: number;
  judge?: string;
  canary?: 'pass' | 'fail';
  datePublished?: string;
}

export interface ModelSummary {
  model: string;
  infer?: { pass: boolean; dies?: number; vramMib?: number; gpuPct?: number; extras?: string[]; note?: string };
  launches?: { pass: boolean; perToken: number; baseline?: number };
  short?: { pass: boolean; prefillTps: number; decodeTps: number; inTokens?: number; outTokens?: number };
  long8k?: { pass: boolean; prefillTps: number; decodeTps: number; inTokens?: number; outTokens?: number; gpuPct?: number };
  long64k?: { pass: boolean; prefillTps: number; decodeTps: number; inTokens?: number; outTokens?: number; gpuPct?: number };
  mcp?: { pass: boolean; passed: number; total: number };
}

export const RELEASES_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', 'reports', 'releases');
const CATALOG_PREFIX = '../../models.jsonld';

const prop = (name: string, value: string | number | boolean, unitText?: string): PropertyValue =>
  ({ '@type': 'PropertyValue', name, value, ...(unitText ? { unitText } : {}) });

const getProp = (props: PropertyValue[] | undefined, name: string): string | number | boolean | undefined =>
  props?.find((p) => p.name === name)?.value;

const getNum = (props: PropertyValue[] | undefined, name: string): number | undefined => {
  const v = getProp(props, name);
  return typeof v === 'number' ? v : undefined;
};

/** Resolve a release identifier like "v2.4.0-sm37" or an explicit file path. */
export function resolveReportPath(nameOrPath: string, dir: string = RELEASES_DIR): string {
  if (existsSync(nameOrPath)) return resolve(nameOrPath);
  const withExt = nameOrPath.endsWith('.jsonld') ? nameOrPath : `${nameOrPath}.jsonld`;
  const candidate = resolve(dir, withExt);
  if (existsSync(candidate)) return candidate;
  throw new Error(`release report not found: "${nameOrPath}" (checked ${candidate})`);
}

/** List committed release report paths sorted ascending by filename. */
export function listReleaseReports(runner?: string, dir: string = RELEASES_DIR): string[] {
  if (!existsSync(dir)) return [];
  return readdirSync(dir)
    .filter((f) => f.endsWith('.jsonld') && (!runner || f.endsWith(`-${runner}.jsonld`)))
    .sort()
    .map((f) => join(dir, f));
}

export function loadReleaseReport(nameOrPath: string, dir: string = RELEASES_DIR): ReleaseReportDoc {
  const file = resolveReportPath(nameOrPath, dir);
  const doc = JSON.parse(readFileSync(file, 'utf8')) as ReleaseReportDoc;
  if (doc['@context'] !== 'https://schema.org' || !Array.isArray(doc['@graph'])) {
    throw new Error(`invalid Schema.org JSON-LD report: ${file}`);
  }
  return doc;
}

export function writeReleaseReport(file: string, doc: ReleaseReportDoc): void {
  mkdirSync(dirname(resolve(file)), { recursive: true });
  writeFileSync(file, JSON.stringify(doc, null, 2) + '\n');
}

function reportHeader(doc: ReleaseReportDoc): { report: ReportNode; observations: ObservationNode[] } {
  const report = doc['@graph'].find((n) => n['@id'] === '#report') as ReportNode | undefined;
  const list = doc['@graph'].find((n) => n['@id'] === '#observations') as ObservationListNode | undefined;
  if (!report || !list) throw new Error('report missing #report or #observations node');
  return { report, observations: list.itemListElement };
}

function parseVramReason(reason: string | undefined): { vramMib?: number; dies?: number } {
  if (!reason) return {};
  const m = /(\d+)\s*MiB across (\d+)\s*die/.exec(reason);
  return m ? { vramMib: Number(m[1]), dies: Number(m[2]) } : {};
}

function parseVramMetric(vramMib: string | undefined): { vramMib?: number; dies?: number } {
  if (!vramMib) return {};
  const m = /(\d+)\/(\d+)die/.exec(vramMib);
  return m ? { vramMib: Number(m[1]), dies: Number(m[2]) } : {};
}

interface RawReply {
  model: string;
  prompt: string;
  pass: boolean;
  metrics?: { inTokens?: number; outTokens?: number; prefillTps?: number; decodeTps?: number; gpuPct?: number; vramMib?: string };
  checks?: Record<string, { pass: boolean; reason: string }>;
}

interface RawLaunchRow {
  model: string;
  measured?: number;
  baseline?: number;
  verdict: string;
  pass: boolean;
}

interface RawEvalRow {
  model: string;
  case: string;
  error?: string;
  grading?: { summary: { passed: number; total: number; pass_rate: number } };
}

interface RawArtifact {
  test?: string;
  results?: unknown[];
  launches?: RawLaunchRow[];
  mcp?: RawEvalRow[];
  byModel?: Record<string, unknown>;
}

function obsId(modelSlug: string, technique: StageTechnique): string {
  return `#obs/${modelSlug}/${technique.replace(/:/g, '-')}`;
}

/**
 * Convert one or more CI JSON artifacts (pipeline.ts or standalone scripts)
 * into a Schema.org JSON-LD release report, merging into `existing` if given.
 */
export function ingestArtifacts(
  artifacts: RawArtifact[],
  meta: ReleaseMeta,
  existing?: ReleaseReportDoc,
  catalog: Catalog = loadCatalog(),
): ReleaseReportDoc {
  const now = meta.datePublished ?? new Date().toISOString();
  const obsMap = new Map<string, ObservationNode>();
  if (existing) {
    for (const o of reportHeader(existing).observations) obsMap.set(o['@id'], o);
  }

  const aboutRef = (model: string): { ref: string; slug: string } => {
    const entry = catalog.byIdentifier.get(model);
    if (!entry) throw new Error(`model "${model}" is not in cicd/models.jsonld`);
    const slug = entry.id.replace(/^#model\//, '');
    return { ref: `${CATALOG_PREFIX}${entry.id}`, slug };
  };

  const ingestReplies = (replies: RawReply[]) => {
    const byModelInfer = new Map<string, RawReply[]>();
    for (const r of replies) {
      if (r.prompt === 'speech-rewrite' || r.prompt === 'farewell-summary' || r.prompt === 'farewell-summary-64k') {
        const { ref, slug } = aboutRef(r.model);
        const tech: StageTechnique = r.prompt === 'speech-rewrite'
          ? 'throughput:speech-rewrite'
          : r.prompt === 'farewell-summary'
            ? 'throughput:farewell-summary'
            : 'throughput:farewell-summary-64k';
        const props: PropertyValue[] = [prop('pass', r.pass)];
        if (r.metrics?.prefillTps !== undefined) props.push(prop('prefillTps', r.metrics.prefillTps, 'tok/s'));
        if (r.metrics?.decodeTps !== undefined) props.push(prop('decodeTps', r.metrics.decodeTps, 'tok/s'));
        if (r.metrics?.inTokens !== undefined) props.push(prop('inTokens', r.metrics.inTokens, 'tokens'));
        if (r.metrics?.outTokens !== undefined) props.push(prop('outTokens', r.metrics.outTokens, 'tokens'));
        if (r.metrics?.gpuPct !== undefined) props.push(prop('gpuPct', r.metrics.gpuPct, '%'));
        const vm = parseVramMetric(r.metrics?.vramMib);
        if (vm.vramMib !== undefined) props.push(prop('vramMib', vm.vramMib, 'MiB'));
        if (vm.dies !== undefined) props.push(prop('dies', vm.dies, 'dies'));
        const id = obsId(slug, tech);
        obsMap.set(id, {
          '@id': id,
          '@type': 'Observation',
          observationAbout: { '@id': ref },
          measurementTechnique: tech,
          observationDate: now,
          value: { '@type': 'QuantitativeValue', value: r.metrics?.decodeTps ?? 0, unitText: 'tok/s' },
          additionalProperty: props,
        });
      } else {
        const list = byModelInfer.get(r.model) ?? [];
        list.push(r);
        byModelInfer.set(r.model, list);
      }
    }
    for (const [model, list] of byModelInfer) {
      const { ref, slug } = aboutRef(model);
      const pass = list.every((r) => r.pass);
      const first = list[0];
      const vram = parseVramReason(first.checks?.dies?.reason ?? first.checks?.resident?.reason);
      const props: PropertyValue[] = [
        prop('pass', pass),
        prop('prompts', list.map((r) => `${r.prompt}:${r.pass ? 'pass' : 'fail'}`).join(',')),
      ];
      if (vram.vramMib !== undefined) props.push(prop('vramMib', vram.vramMib, 'MiB'));
      if (vram.dies !== undefined) props.push(prop('dies', vram.dies, 'dies'));
      const failedChecks = list.flatMap((r) =>
        Object.entries(r.checks ?? {}).filter(([, v]) => !v.pass).map(([k, v]) => `${k}: ${v.reason}`),
      );
      if (failedChecks.length) props.push(prop('failedChecks', failedChecks.join('; ')));
      const id = obsId(slug, 'models');
      obsMap.set(id, {
        '@id': id,
        '@type': 'Observation',
        observationAbout: { '@id': ref },
        measurementTechnique: 'models',
        observationDate: now,
        value: pass ? 'pass' : 'fail',
        additionalProperty: props,
      });
    }
  };

  const ingestLaunches = (rows: RawLaunchRow[]) => {
    for (const row of rows) {
      if (row.measured === undefined) continue;
      const { ref, slug } = aboutRef(row.model);
      const props: PropertyValue[] = [prop('pass', row.pass), prop('verdict', row.verdict)];
      if (row.baseline !== undefined) props.push(prop('baseline', row.baseline, 'launches/tok'));
      const id = obsId(slug, 'launches');
      obsMap.set(id, {
        '@id': id,
        '@type': 'Observation',
        observationAbout: { '@id': ref },
        measurementTechnique: 'launches',
        observationDate: now,
        value: { '@type': 'QuantitativeValue', value: row.measured, unitText: 'launches/tok' },
        additionalProperty: props,
      });
    }
  };

  const ingestEval = (rows: RawEvalRow[]) => {
    const byModel = new Map<string, RawEvalRow[]>();
    for (const row of rows) {
      const list = byModel.get(row.model) ?? [];
      list.push(row);
      byModel.set(row.model, list);
    }
    for (const [model, list] of byModel) {
      const { ref, slug } = aboutRef(model);
      let passed = 0;
      let total = 0;
      let allPass = true;
      const caseNotes: string[] = [];
      for (const r of list) {
        if (r.error || !r.grading) {
          allPass = false;
          caseNotes.push(`${r.case}:error`);
        } else {
          passed += r.grading.summary.passed;
          total += r.grading.summary.total;
          if (r.grading.summary.pass_rate < 1) allPass = false;
          caseNotes.push(`${r.case}:${r.grading.summary.passed}/${r.grading.summary.total}`);
        }
      }
      const id = obsId(slug, 'mcp-eval');
      obsMap.set(id, {
        '@id': id,
        '@type': 'Observation',
        observationAbout: { '@id': ref },
        measurementTechnique: 'mcp-eval',
        observationDate: now,
        value: { '@type': 'QuantitativeValue', value: passed, maxValue: total, unitText: 'checks' },
        additionalProperty: [prop('pass', allPass), prop('cases', caseNotes.join(','))],
      });
    }
  };

  for (const a of artifacts) {
    if (a.test === 'pipeline') {
      if (Array.isArray(a.results)) ingestReplies(a.results as RawReply[]);
      if (Array.isArray(a.launches)) ingestLaunches(a.launches);
      if (Array.isArray(a.mcp)) ingestEval(a.mcp);
    } else if (a.test === 'launches') {
      if (Array.isArray(a.results)) ingestLaunches(a.results as RawLaunchRow[]);
    } else if (a.test === 'mcp-eval') {
      if (Array.isArray(a.results)) ingestEval(a.results as RawEvalRow[]);
    } else if (Array.isArray(a.results)) {
      ingestReplies(a.results as RawReply[]);
    }
  }

  const envProps: PropertyValue[] = [prop('runner', meta.runner)];
  if (meta.gpu) envProps.push(prop('gpu', meta.gpu));
  if (meta.cuda) envProps.push(prop('cuda', meta.cuda));
  if (meta.vramPerDieMib !== undefined) envProps.push(prop('vramPerDieMib', meta.vramPerDieMib, 'MiB'));
  if (meta.judge) envProps.push(prop('judge', meta.judge));
  if (meta.canary) envProps.push(prop('canary', meta.canary));

  const sorted = Array.from(obsMap.values()).sort((a, b) => a['@id'].localeCompare(b['@id']));
  const reportNumber = `${meta.release}-${meta.runner}`;
  return {
    '@context': 'https://schema.org',
    '@graph': [
      {
        '@id': '#report',
        '@type': 'Report',
        reportNumber,
        name: `ollama37 ${meta.release} (${meta.runner}) test report`,
        datePublished: now,
        about: {
          '@type': 'SoftwareApplication',
          name: 'ollama37',
          softwareVersion: meta.release,
          identifier: meta.commit,
        },
        additionalProperty: envProps,
        mainEntity: { '@id': '#observations' },
      },
      {
        '@id': '#observations',
        '@type': 'ItemList',
        itemListElement: sorted,
      },
    ],
  };
}

/** Extract flat per-model summaries from a Schema.org release report. */
export function summarizeReport(doc: ReleaseReportDoc, catalog: Catalog = loadCatalog()): Map<string, ModelSummary> {
  const byId = new Map(catalog.models.map((m) => [m.id, m.identifier]));
  const out = new Map<string, ModelSummary>();
  for (const obs of reportHeader(doc).observations) {
    const localId = obs.observationAbout['@id'].replace(CATALOG_PREFIX, '');
    const model = byId.get(localId) ?? localId.replace(/^#model\//, '');
    const row = out.get(model) ?? { model };
    const props = obs.additionalProperty;
    const pass = getProp(props, 'pass') === true || obs.value === 'pass';

    if (obs.measurementTechnique === 'models') {
      const promptStr = typeof getProp(props, 'prompts') === 'string' ? String(getProp(props, 'prompts')) : '';
      const labels: Record<string, string> = { image: 'img', audio: 'aud', 'time-tool': 'tool' };
      const extras = promptStr
        .split(',')
        .map((p) => p.split(':'))
        .filter(([name, status]) => name in labels && status === 'pass')
        .map(([name]) => labels[name]);
      row.infer = {
        pass,
        dies: getNum(props, 'dies'),
        vramMib: getNum(props, 'vramMib'),
        ...(extras.length ? { extras } : {}),
        note: typeof getProp(props, 'failedChecks') === 'string' ? String(getProp(props, 'failedChecks')) : undefined,
      };
    } else if (obs.measurementTechnique === 'launches' && typeof obs.value === 'object') {
      row.launches = { pass, perToken: obs.value.value, baseline: getNum(props, 'baseline') };
    } else if (obs.measurementTechnique === 'throughput:speech-rewrite') {
      const decode = getNum(props, 'decodeTps') ?? (typeof obs.value === 'object' ? obs.value.value : 0);
      row.short = {
        pass,
        prefillTps: getNum(props, 'prefillTps') ?? 0,
        decodeTps: decode,
        inTokens: getNum(props, 'inTokens'),
        outTokens: getNum(props, 'outTokens'),
      };
    } else if (obs.measurementTechnique === 'throughput:farewell-summary') {
      const decode = getNum(props, 'decodeTps') ?? (typeof obs.value === 'object' ? obs.value.value : 0);
      row.long8k = {
        pass,
        prefillTps: getNum(props, 'prefillTps') ?? 0,
        decodeTps: decode,
        inTokens: getNum(props, 'inTokens'),
        outTokens: getNum(props, 'outTokens'),
        gpuPct: getNum(props, 'gpuPct'),
      };
    } else if (obs.measurementTechnique === 'throughput:farewell-summary-64k') {
      const decode = getNum(props, 'decodeTps') ?? (typeof obs.value === 'object' ? obs.value.value : 0);
      row.long64k = {
        pass,
        prefillTps: getNum(props, 'prefillTps') ?? 0,
        decodeTps: decode,
        inTokens: getNum(props, 'inTokens'),
        outTokens: getNum(props, 'outTokens'),
        gpuPct: getNum(props, 'gpuPct'),
      };
    } else if (obs.measurementTechnique === 'mcp-eval' && typeof obs.value === 'object') {
      row.mcp = { pass, passed: obs.value.value, total: obs.value.maxValue ?? obs.value.value };
    }
    out.set(model, row);
  }
  return out;
}

export type DiffStatus = 'FAIL' | 'REGRESSED' | 'NEW' | 'RETIRED' | 'IMPROVED' | 'UNCHANGED';

export interface ModelDiff {
  model: string;
  status: DiffStatus;
  isNew?: boolean;
  reasons: string[];
  base?: ModelSummary;
  head?: ModelSummary;
  launchDelta?: number;
  shortPrefillPct?: number;
  shortDecodePct?: number;
  longPrefillPct?: number;
  longDecodePct?: number;
  long64kPrefillPct?: number;
  long64kDecodePct?: number;
  mcpDelta?: number;
}

export interface ReleaseDiff {
  baseReport: ReportNode;
  headReport: ReportNode;
  thresholdPct: number;
  rows: ModelDiff[];
}

const pctDelta = (a: number | undefined, b: number | undefined): number | undefined =>
  a && b !== undefined ? Math.round(((b - a) / a) * 1000) / 10 : undefined;

const rowPass = (s: ModelSummary | undefined): boolean => {
  if (!s) return true;
  return (s.infer?.pass ?? true) && (s.launches?.pass ?? true) && (s.short?.pass ?? true) && (s.long8k?.pass ?? true) && (s.long64k?.pass ?? true) && (s.mcp?.pass ?? true);
};

/** Diff two release reports with configurable throughput regression threshold (default 5%). */
export function diffReports(baseDoc: ReleaseReportDoc, headDoc: ReleaseReportDoc, thresholdPct = 5, catalog: Catalog = loadCatalog()): ReleaseDiff {
  const baseMap = summarizeReport(baseDoc, catalog);
  const headMap = summarizeReport(headDoc, catalog);
  const models = Array.from(new Set([...baseMap.keys(), ...headMap.keys()])).sort();
  const rows: ModelDiff[] = [];

  for (const model of models) {
    const base = baseMap.get(model);
    const head = headMap.get(model);
    const reasons: string[] = [];

    if (!base && head) {
      const ok = rowPass(head);
      if (!ok) {
        if (head.infer && !head.infer.pass) reasons.push(`infer failed${head.infer.note ? ` (${head.infer.note})` : ''}`);
        if (head.launches && !head.launches.pass) reasons.push(`launches failed (${head.launches.perToken})`);
        if (head.mcp && !head.mcp.pass) reasons.push(`mcp ${head.mcp.passed}/${head.mcp.total}`);
        if (reasons.length === 0) reasons.push('new model failed checks');
      }
      rows.push({ model, status: ok ? 'NEW' : 'FAIL', isNew: true, reasons, head });
      continue;
    }
    if (base && !head) {
      const desc = catalog.byIdentifier.get(model)?.description;
      rows.push({ model, status: 'RETIRED', reasons: [desc ?? 'removed from active set'], base });
      continue;
    }

    const launchDelta = base?.launches && head?.launches ? Math.round((head.launches.perToken - base.launches.perToken) * 10) / 10 : undefined;
    const shortPrefillPct = pctDelta(base?.short?.prefillTps, head?.short?.prefillTps);
    const shortDecodePct = pctDelta(base?.short?.decodeTps, head?.short?.decodeTps);
    const longPrefillPct = pctDelta(base?.long8k?.prefillTps, head?.long8k?.prefillTps);
    const longDecodePct = pctDelta(base?.long8k?.decodeTps, head?.long8k?.decodeTps);
    const long64kPrefillPct = pctDelta(base?.long64k?.prefillTps, head?.long64k?.prefillTps);
    const long64kDecodePct = pctDelta(base?.long64k?.decodeTps, head?.long64k?.decodeTps);
    const mcpDelta = base?.mcp && head?.mcp ? head.mcp.passed - base.mcp.passed : undefined;

    let failed = !rowPass(head);
    let regressed = false;
    let improved = false;

    if (head?.infer && !head.infer.pass) reasons.push(`infer failed${head.infer.note ? ` (${head.infer.note})` : ''}`);
    if (head?.launches && !head.launches.pass) reasons.push(`launches failed (${head.launches.perToken})`);
    if (head?.mcp && !head.mcp.pass) reasons.push(`mcp ${head.mcp.passed}/${head.mcp.total}`);
    if (launchDelta !== undefined && launchDelta > 0) {
      regressed = true;
      reasons.push(`launches +${launchDelta}`);
    } else if (launchDelta !== undefined && launchDelta < 0) {
      improved = true;
    }
    if (mcpDelta !== undefined && mcpDelta < 0) {
      regressed = true;
      reasons.push(`mcp ${base!.mcp!.passed}/${base!.mcp!.total} → ${head!.mcp!.passed}/${head!.mcp!.total}`);
    } else if (mcpDelta !== undefined && mcpDelta > 0) {
      improved = true;
    }
    for (const [label, pct] of [
      ['short prefill', shortPrefillPct],
      ['short decode', shortDecodePct],
      ['8k prefill', longPrefillPct],
      ['8k decode', longDecodePct],
      ['64k prefill', long64kPrefillPct],
      ['64k decode', long64kDecodePct],
    ] as [string, number | undefined][]) {
      if (pct !== undefined && pct <= -thresholdPct) {
        regressed = true;
        reasons.push(`${label} ${pct}%`);
      } else if (pct !== undefined && pct >= thresholdPct) {
        improved = true;
      }
    }

    const status: DiffStatus = failed ? 'FAIL' : regressed ? 'REGRESSED' : improved ? 'IMPROVED' : 'UNCHANGED';
    rows.push({ model, status, reasons, base, head, launchDelta, shortPrefillPct, shortDecodePct, longPrefillPct, longDecodePct, long64kPrefillPct, long64kDecodePct, mcpDelta });
  }

  return {
    baseReport: reportHeader(baseDoc).report,
    headReport: reportHeader(headDoc).report,
    thresholdPct,
    rows,
  };
}

const fmtPct = (v: number | undefined, thresh: number): string => {
  if (v === undefined) return '';
  const s = `${v > 0 ? '+' : ''}${v}%`;
  return v <= -thresh ? ` (**${s}**)` : ` (${s})`;
};

const fmtLaunch = (s: ModelSummary | undefined, delta?: number): string => {
  if (!s?.launches) return '—';
  const base = `${s.launches.perToken}`;
  if (delta === undefined || delta === 0) return base;
  return delta > 0 ? `${base} (**+${delta}**)` : `${base} (${delta})`;
};

const fmtPair = (
  tp: { prefillTps: number; decodeTps: number } | undefined,
  pPct?: number,
  dPct?: number,
  thresh = 5,
): string => (tp ? `${tp.prefillTps}${fmtPct(pPct, thresh)} / ${tp.decodeTps}${fmtPct(dPct, thresh)}` : '—');

const fmtMcp = (s: ModelSummary | undefined, base?: ModelSummary): string => {
  if (!s?.mcp) return '—';
  const cur = s.mcp.pass ? `${s.mcp.passed}/${s.mcp.total}` : `**${s.mcp.passed}/${s.mcp.total}**`;
  if (base?.mcp && base.mcp.passed !== s.mcp.passed) {
    return `${base.mcp.passed}/${base.mcp.total} → ${cur}`;
  }
  return cur;
};

const fmtInfer = (s: ModelSummary | undefined): string => {
  if (!s?.infer) return '—';
  if (!s.infer.pass) return '**FAIL**';
  return s.infer.extras?.length ? `PASS (${s.infer.extras.join(', ')})` : 'PASS';
};

const envLine = (r: ReportNode): string => {
  const parts = [`commit \`${r.about.identifier}\``, `date \`${r.datePublished.slice(0, 10)}\``];
  for (const p of r.additionalProperty) parts.push(`${p.name} \`${p.value}${p.unitText ? ` ${p.unitText}` : ''}\``);
  return parts.join(' · ');
};

function matrixTable(rows: ModelSummary[]): string[] {
  const has64k = rows.some((s) => s.long64k !== undefined);
  return [
    `| Model | Infer | Launches/tok | Short P / D (tok/s) | 8k P / D (tok/s) |${has64k ? ' 64k P / D (tok/s) |' : ''} MCP |`,
    `| :--- | :---: | ---: | :---: | :---: |${has64k ? ' :---: |' : ''} :---: |`,
    ...rows.map((s) =>
      `| \`${s.model}\` | ${fmtInfer(s)} | ${fmtLaunch(s)} | ${fmtPair(s.short)} | ${fmtPair(s.long8k)} |${has64k ? ` ${fmtPair(s.long64k)} |` : ''} ${fmtMcp(s)} |`,
    ),
  ];
}

function diffTable(rows: ModelDiff[], thresh: number): string[] {
  const has64k = rows.some((d) => d.head?.long64k !== undefined || d.base?.long64k !== undefined);
  return [
    `| Model | Status | Infer | Launches/tok | Short P / D (tok/s) | 8k P / D (tok/s) |${has64k ? ' 64k P / D (tok/s) |' : ''} MCP |`,
    `| :--- | :---: | :---: | ---: | :---: | :---: |${has64k ? ' :---: |' : ''} :---: |`,
    ...rows.map((d) => {
      const badge = d.isNew && d.status === 'FAIL'
        ? '**NEW (FAIL)**'
        : d.status === 'FAIL' || d.status === 'REGRESSED'
          ? `**${d.status}**`
          : d.status;
      return `| \`${d.model}\` | ${badge} | ${fmtInfer(d.head)} | ${fmtLaunch(d.head, d.launchDelta)} | ${fmtPair(d.head?.short, d.shortPrefillPct, d.shortDecodePct, thresh)} | ${fmtPair(d.head?.long8k, d.longPrefillPct, d.longDecodePct, thresh)} |${has64k ? ` ${fmtPair(d.head?.long64k, d.long64kPrefillPct, d.long64kDecodePct, thresh)} |` : ''} ${fmtMcp(d.head, d.base)} |`;
    }),
  ];
}

/** Render a standalone release-to-release diff report (glance -> changed -> folded unchanged). */
export function renderDiffMarkdown(diff: ReleaseDiff): string {
  const failed = diff.rows.filter((r) => r.status === 'FAIL');
  const regressed = diff.rows.filter((r) => r.status === 'REGRESSED');
  const problems = [...failed, ...regressed];
  const changed = diff.rows.filter((r) => r.status !== 'UNCHANGED');
  const unchanged = diff.rows.filter((r) => r.status === 'UNCHANGED');
  const newCount = diff.rows.filter((r) => r.isNew).length;
  const retiredCount = diff.rows.filter((r) => r.status === 'RETIRED').length;
  const passedCount = diff.rows.length - failed.length - regressed.length - retiredCount;
  const verdict = failed.length ? '**FAIL**' : regressed.length ? '**REGRESSED**' : '**PASS**';

  const lines: string[] = [
    `# Release Diff — ${diff.baseReport.reportNumber} → ${diff.headReport.reportNumber}`,
    '',
    `${verdict} · ${passedCount} passed · ${failed.length} failed · ${regressed.length} regressed · ${newCount} new · ${retiredCount} retired`,
    '',
    `Head: ${envLine(diff.headReport)}`,
    '',
  ];

  if (problems.length) {
    lines.push('## Exceptions', '', '| Model | Status | Reason |', '| :--- | :---: | :--- |');
    for (const p of problems) {
      const label = p.isNew ? '**NEW (FAIL)**' : `**${p.status}**`;
      lines.push(`| \`${p.model}\` | ${label} | ${p.reasons.join('; ')} |`);
    }
    lines.push('');
  }

  lines.push(`## Changes vs \`${diff.baseReport.reportNumber}\` (threshold ${diff.thresholdPct}%)`, '');
  if (changed.length) lines.push(...diffTable(changed, diff.thresholdPct), '');
  else lines.push('No regressions, improvements, additions, or retirements.', '');

  const retired = diff.rows.filter((r) => r.status === 'RETIRED');
  if (retired.length) {
    lines.push('### Retired from this release', '');
    for (const r of retired) lines.push(`- \`${r.model}\`: ${r.reasons.join('; ')}`);
    lines.push('');
  }

  if (unchanged.length) {
    lines.push(`<details><summary>Unchanged passing models (${unchanged.length})</summary>`, '', ...diffTable(unchanged, diff.thresholdPct), '', '</details>', '');
  }
  return lines.join('\n');
}

/** Render an ISO/IEC/IEEE 29119-3 layered Markdown release report (glance -> diff -> folded matrix). */
export function renderReleaseMarkdown(
  doc: ReleaseReportDoc,
  opts: { baseline?: ReleaseReportDoc; thresholdPct?: number; catalog?: Catalog } = {},
): string {
  const catalog = opts.catalog ?? loadCatalog();
  const { report } = reportHeader(doc);
  const summaries = summarizeReport(doc, catalog);
  const allRows = Array.from(summaries.values()).sort((a, b) => a.model.localeCompare(b.model));
  const diff = opts.baseline ? diffReports(opts.baseline, doc, opts.thresholdPct ?? 5, catalog) : undefined;

  const failedRows = allRows.filter((s) => !rowPass(s));
  const regressedRows = diff ? diff.rows.filter((r) => r.status === 'REGRESSED') : [];
  const newCount = diff ? diff.rows.filter((r) => r.isNew).length : 0;
  const retiredCount = diff ? diff.rows.filter((r) => r.status === 'RETIRED').length : 0;
  const passedCount = allRows.length - failedRows.length;
  const verdict = failedRows.length ? '**FAIL**' : regressedRows.length ? '**REGRESSED**' : '**PASS**';

  const chips = [
    `${passedCount} passed`,
    `${failedRows.length} failed`,
    ...(diff ? [`${regressedRows.length} regressed`, `${newCount} new`, `${retiredCount} retired`] : []),
  ];

  const lines: string[] = [
    `# Test Report — ${report.about.softwareVersion} (${getProp(report.additionalProperty, 'runner') ?? 'unknown'})`,
    '',
    `${verdict} · ${chips.join(' · ')}`,
    '',
    envLine(report),
    '',
  ];

  if (failedRows.length || regressedRows.length) {
    lines.push('## Exceptions', '', '| Model | Status | Detail |', '| :--- | :---: | :--- |');
    for (const f of failedRows) {
      const reasons: string[] = [];
      if (f.infer && !f.infer.pass) reasons.push(`infer failed${f.infer.note ? ` (${f.infer.note})` : ''}`);
      if (f.launches && !f.launches.pass) reasons.push(`launches ${f.launches.perToken}`);
      if (f.short && !f.short.pass) reasons.push('short throughput failed');
      if (f.long8k && !f.long8k.pass) reasons.push('8k throughput failed');
      if (f.long64k && !f.long64k.pass) reasons.push('64k throughput failed');
      if (f.mcp && !f.mcp.pass) reasons.push(`mcp ${f.mcp.passed}/${f.mcp.total}`);
      lines.push(`| \`${f.model}\` | **FAIL** | ${reasons.join('; ')} |`);
    }
    for (const r of regressedRows) {
      lines.push(`| \`${r.model}\` | **REGRESSED** | ${r.reasons.join('; ')} |`);
    }
    lines.push('');
  }

  if (diff) {
    const changed = diff.rows.filter((r) => r.status !== 'UNCHANGED');
    lines.push(`## Changes vs \`${diff.baseReport.reportNumber}\``, '');
    if (changed.length) lines.push(...diffTable(changed, diff.thresholdPct), '');
    else lines.push('No regressions, improvements, additions, or retirements.', '');
    const retired = diff.rows.filter((r) => r.status === 'RETIRED');
    if (retired.length) {
      lines.push('### Retired from this release', '');
      for (const r of retired) lines.push(`- \`${r.model}\`: ${r.reasons.join('; ')}`);
      lines.push('');
    }
  }

  const coreSet = new Set(catalog.sets.core.map((m) => m.identifier));
  const coreRows = allRows.filter((r) => coreSet.has(r.model));
  const otherRows = allRows.filter((r) => !coreSet.has(r.model));

  lines.push('## Core Models', '');
  if (coreRows.length) lines.push(...matrixTable(coreRows), '');
  else lines.push('_No core models in this report._', '');

  if (otherRows.length) {
    lines.push(`<details><summary>Coverage & other models (${otherRows.length})</summary>`, '', ...matrixTable(otherRows), '', '</details>', '');
  }
  return lines.join('\n');
}

/** Render a single model's trajectory across releases (Layer 4 trend lens). */
export function renderModelTrendMarkdown(model: string, docs: ReleaseReportDoc[], catalog: Catalog = loadCatalog()): string {
  const entries = docs
    .map((doc) => ({ report: reportHeader(doc).report, s: summarizeReport(doc, catalog).get(model) }))
    .filter((e): e is { report: ReportNode; s: ModelSummary } => e.s !== undefined);
  const has64k = entries.some((e) => e.s.long64k !== undefined);
  const lines: string[] = [
    `# Model Trend — \`${model}\``,
    '',
    `| Release | Commit | Infer | Launches/tok | Short P / D (tok/s) | 8k P / D (tok/s) |${has64k ? ' 64k P / D (tok/s) |' : ''} MCP |`,
    `| :--- | :--- | :---: | ---: | :---: | :---: |${has64k ? ' :---: |' : ''} :---: |`,
  ];
  for (const { report, s } of entries) {
    lines.push(
      `| \`${report.reportNumber}\` | \`${report.about.identifier}\` | ${fmtInfer(s)} | ${fmtLaunch(s)} | ${fmtPair(s.short)} | ${fmtPair(s.long8k)} |${has64k ? ` ${fmtPair(s.long64k)} |` : ''} ${fmtMcp(s)} |`,
    );
  }
  if (entries.length === 0) lines.push(`| _no recorded runs for \`${model}\`_ | — | — | — | — | — |${has64k ? ' — |' : ''} — |`);
  lines.push('');
  return lines.join('\n');
}
