/**
 * The script checks on a reply and on its tool calls (#542). Used only by lib/ollama.ts.
 *
 * Decides what a script can, before the judge is asked anything: the reply has
 * text (letters or digits), is not one short unit tiled to its length, and holds
 * the string the prompt planted, if it planted one. It cannot tell language from
 * fluent word salad -- that is the judge's question, and every reply goes on to it.
 */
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
