/**
 * The script checks (#542): each rule that passes or fails what a test measured,
 * as a pure function, apart from the code that drives the model and measures.
 *
 * On a reply, decides what a script can, before the judge is asked anything: the
 * reply has text (letters or digits), is not one short unit tiled to its length,
 * and holds the string the prompt planted, if it planted one. It cannot tell
 * language from fluent word salad -- that is the judge's question, and every reply
 * goes on to it. The rest check a reply's tool calls, where its weights sit on the
 * GPU, its context window, and a model's launches per token against its baseline.
 */
import { config } from './config.js';
import type { DieUsage } from './gpu.js';
import type { ToolResult } from './mcp.js';

export interface Reply {
  /** The answer field. Empty when a thinking model spent its budget reasoning. */
  response: string;
  /** Reasoning, when the model emits it separately. */
  thinking: string;
  /** `stop`, `length` (the budget ended it), ... */
  doneReason: string;
  evalCount: number;
}

export interface Verdict {
  pass: boolean;
  reason: string;
}

/** The text a reader should see: the answer, else the reasoning when that is all there is. */
export const readable = (r: Reply): string => r.response.trim() || r.thinking.trim();

/**
 * The text handed to the judge. When a thinking model hit the output token
 * budget before emitting an answer (`doneReason === 'length'` with an empty
 * `response`), mark the cutoff in the same style as `judge.ts`'s `cut()` so
 * the judge does not mistake a token-budget cutoff for broken output (#804).
 */
export function replyForJudge(r: Reply): string {
  const text = readable(r);
  if (!r.response.trim() && r.doneReason === 'length' && text) {
    const limit = r.evalCount > 0 ? `${r.evalCount}-token ` : '';
    return `${text}... (cut here at the ${limit}output limit)`;
  }
  return text;
}

/** True when `s` is its first `u` characters repeated, for a unit of 1..50. Short replies are exempt. */
function isLoop(s: string): boolean {
  for (let u = 1; u <= 50; u++) {
    if (s.length < Math.max(100, 5 * u)) continue;
    if (s.slice(0, u).repeat(Math.ceil(s.length / u) + 1).slice(0, s.length) === s) return true;
  }
  return false;
}

export function check(r: Reply, expect?: string, reject: string[] = []): Verdict {
  const text = readable(r);
  if (!text) return { pass: false, reason: 'no text in response or thinking' };
  if (!/[\p{L}\p{N}]/u.test(text)) return { pass: false, reason: 'no letters or digits' };
  if (isLoop(text)) return { pass: false, reason: 'one short unit repeated to fill the reply' };
  // A refusal ("I cannot see images") is fluent text the judge would pass; it means
  // the media never reached the model, so it fails here. The answer field only:
  // reasoning about what it cannot see is not a refusal.
  const said = r.response.toLowerCase();
  const refused = reject.find((p) => said.includes(p.toLowerCase()));
  if (refused) return { pass: false, reason: `refused: "${refused}"` };
  if (expect && !r.response.includes(expect) && !r.thinking.includes(expect)) {
    return { pass: false, reason: `expected "${expect}" is missing` };
  }
  return { pass: true, reason: expect ? `has text; contains "${expect}"` : 'has text' };
}

/** A tool call the model made: the tool's name and the arguments it passed. */
export interface ToolCall { name: string; args: Record<string, unknown> }

/**
 * The tool calls of one conversation: a tool was called, it exists, its required
 * arguments (per tool, from the menu) were given, and it ran without error.
 */
export function toolCalls(calls: ToolCall[], results: ToolResult[], required: Record<string, string[]>): Verdict {
  const unknown = calls.filter((c) => !(c.name in required)).map((c) => c.name);
  const missing = calls.flatMap((c) => (required[c.name] ?? []).filter((k) => !(k in c.args)).map((k) => `${c.name}.${k}`));
  const failed = results.filter((r) => r.isError).map((r) => r.name);
  return calls.length === 0
    ? { pass: false, reason: 'no tool was called' }
    : unknown.length ? { pass: false, reason: `unknown tool: ${unknown.join(', ')}` }
    : missing.length ? { pass: false, reason: `missing required args: ${missing.join(', ')}` }
    : failed.length ? { pass: false, reason: `tool returned an error: ${failed.join(', ')}` }
    : { pass: true, reason: calls.map((c) => c.name).join(', ') };
}

/**
 * Share of a die a model may fill before one more die is expected rather than
 * wasted; 1 unless listed. ornith:35b (~22.8 GB) is ~99.5% of two dies, too tight
 * for KV growth, so three is correct (TC-MODELS-019; run 36710119123).
 */
const HEADROOM: Record<string, number> = { 'ornith:35b': 0.9 };

/** A model may span dies; it may not waste one. */
export const fits = (vram: DieUsage, model: string): boolean =>
  vram.dies <= 1 || vram.totalMib > (vram.dies - 1) * config.dieMib * (HEADROOM[model] ?? 1);

/** Post-run weight placement derived from live /api/ps GPU residency. */
export type PlacementKind = 'vram-fit' | 'sysram-offload';

/** Classify loaded placement from /api/ps gpuPct: 100% stays in VRAM, <100% spills to system RAM. */
export const classifyPlacement = (gpuPct: number): PlacementKind =>
  gpuPct >= 100 ? 'vram-fit' : 'sysram-offload';

/** The model's weights are resident on the GPU, on no more dies than they need. */
export function placement(vram: DieUsage, model: string, gpuPct?: number, kind?: PlacementKind): { resident: Verdict; dies: Verdict } {
  const base = `${vram.totalMib} MiB across ${vram.dies} die(s)`;
  const tag = kind ?? (gpuPct !== undefined ? classifyPlacement(gpuPct) : undefined);
  const reason = gpuPct !== undefined && tag ? `${base}, ${gpuPct}% GPU (${tag})` : base;
  const residentPass = vram.totalMib > 0 && (gpuPct === undefined || gpuPct > 0);
  return { resident: { pass: residentPass, reason }, dies: { pass: fits(vram, model), reason } };
}

/** A prompt that filled the window was cut, so prefill was timed over a prompt nobody sent. */
export const inWindow = (inTokens: number, numCtx: number): Verdict =>
  ({ pass: inTokens < numCtx, reason: `${inTokens} of ${numCtx} tokens` });

/**
 * A long window spilled to CPU measures the CPU, not the card: it must keep the GPU share of the default window.
 * When `allowSpill` is true (model exceeds the card's VRAM ceiling by design, #774), any GPU residency (`gpu > 0`)
 * passes so expected KV-growth expert offload does not false-fail while full-CPU fallback still fails.
 */
export const onGpu = (gpu: number, bar: number, allowSpill = false): Verdict =>
  allowSpill
    ? { pass: gpu > 0, reason: `${gpu}% on GPU (oversized for card)` }
    : { pass: gpu > 0 && gpu >= bar, reason: `${gpu}% on GPU, ${bar}% at the default window` };

/** A model's launches per token against its stored baseline: more means a fusion may be off. */
export function launches(measured: number, base: number | undefined): Verdict {
  if (base === undefined) return { pass: false, reason: 'no baseline: run with --update' };
  if (measured > base) return { pass: false, reason: `${measured - base} more per token than the baseline: a fusion may be off` };
  if (measured < base) return { pass: true, reason: `${base - measured} fewer per token: run with --update to lower the baseline` };
  return { pass: true, reason: 'matches the baseline' };
}

/** A JSON Schema type as the tool's inputSchema names it. */
type SchemaProperty = { type?: string | string[] };

/** The JSON type of a value, as JSON Schema names it. */
const jsonType = (v: unknown): string =>
  v === null ? 'null' : Array.isArray(v) ? 'array' : Number.isInteger(v) ? 'integer' : typeof v === 'number' ? 'number' : typeof v;

/**
 * Where a call's arguments break the tool's schema (#707): each required argument
 * missing, and each typed argument of another JSON type (an integer counts as a
 * number). An argument the schema does not type is not compared.
 */
export function schemaErrors(args: Record<string, unknown>, schema: { properties?: Record<string, SchemaProperty>; required?: string[] }): string[] {
  const errors = (schema.required ?? []).filter((k) => !(k in args)).map((k) => `${k}: missing`);
  for (const [k, v] of Object.entries(args)) {
    const want = schema.properties?.[k]?.type;
    if (want === undefined) continue;
    const wanted = Array.isArray(want) ? want : [want];
    const got = jsonType(v);
    if (!wanted.includes(got) && !(got === 'integer' && wanted.includes('number'))) errors.push(`${k}: ${got}, the schema says ${wanted.join(' or ')}`);
  }
  return errors;
}

/**
 * The tool menu reached the prompt (#707): round 1 prefilled at least 10 tokens per
 * tool more than the question alone did. Null when either count is missing.
 */
export const toolsInPrompt = (withTools: number | undefined, without: number | undefined, tools: number): boolean | null =>
  withTools && without ? withTools - without >= 10 * tools : null;

/** Tokens a request may re-read at the end of the last prompt: its generation prompt can render differently once answered. */
const RERENDER_SLACK = 16;

/** A request's reuse: the whole prompt, what the server prefilled of it, and the most it may prefill. */
export interface Reuse { round: number; promptTokens: number; prefilled?: number; limit?: number }

/**
 * Each request after the first prefilled only what is new (#707): its prompt beyond
 * the previous request's, or, at a new user message, beyond the request that carried
 * the previous one, because a template may drop that exchange's thinking (#624,
 * docs/server-log-metrics.md). `prefilled` is the server's own count, from its log:
 * the API counts the whole prompt, cached or not (#466). Not measured (null) with no
 * second request or a missing count.
 */
export function newTurnOnly(rounds: { round: number; userTurn: number; promptTokens: number; prefilled?: number }[]): { pass: boolean | null; reuse: Reuse[] } {
  const reuse: Reuse[] = rounds.map((r, i) => {
    if (i === 0) return { round: r.round, promptTokens: r.promptTokens, prefilled: r.prefilled };
    const prev = rounds[i - 1];
    const base = r.userTurn === prev.userTurn ? prev : rounds.find((x) => x.userTurn === prev.userTurn)!;
    return { round: r.round, promptTokens: r.promptTokens, prefilled: r.prefilled, limit: r.promptTokens - base.promptTokens + RERENDER_SLACK };
  });
  const later = reuse.slice(1);
  const pass = later.length === 0 || later.some((r) => r.prefilled === undefined) ? null : later.every((r) => r.prefilled! <= r.limit!);
  return { pass, reuse };
}
