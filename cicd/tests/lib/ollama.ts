/**
 * The only code that talks to the model under test (#542).
 *
 *   generate(run, model, 'short-answer')
 *     └─ prompts.yaml['short-answer'] → text, options, judge question
 *          └─ ollama generate → reply
 *               └─ check(reply)
 *                    └─ recorded for the judge, who runs after the GPU is back
 *                         └─ Result { reply, check, judge, pass }
 *
 * `generate` and `converse` (the same, with a tool menu) record into a run, which
 * only runTest makes, so every reply is checked and every reply is judged.
 * `toolRounds` is the other export that returns model text: the evidence of a
 * streamed tool conversation, which mcp-eval.ts saves for its graders (#707). The
 * client is private. The other calls here produce no model text: pull a missing
 * model, read what /api/show reports, load one (an empty prompt), read its GPU
 * share, unload one.
 */
import { readFile } from 'node:fs/promises';
import http from 'node:http';
import https from 'node:https';
import { Ollama, type ChatResponse, type Fetch, type GenerateResponse, type Message, type Tool } from 'ollama';
import type { Menu, ToolResult } from './mcp.js';
import { prompt, type Prompt } from './prompts.js';
import { discPng } from './media.js';
import { toolCalls, type Reply, type ToolCall } from './check.js';
import type { Metrics, Result, Run } from './run.js';
import { config } from './config.js';
import { errorText } from './errors.js';

/**
 * Node's global fetch caps a request at ~300s, and with `stream: false` Ollama
 * sends no headers until generation ends, so a slow K80 generate would be killed
 * mid-flight. node:http has no cap; this deadline is the only one.
 */
function nodeFetch(timeoutMs: number): Fetch {
  return (input, init) =>
    new Promise<Response>((resolve, reject) => {
      const url = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url);
      const body = init?.body as string | undefined;
      const headers: Record<string, string> = {};
      new Headers(init?.headers).forEach((v, k) => (headers[k] = v));
      if (body !== undefined) headers['content-length'] = String(Buffer.byteLength(body));
      const req = (url.protocol === 'https:' ? https : http).request(url, { method: init?.method ?? 'GET', headers }, (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('error', reject);
        res.on('end', () => {
          const h = new Headers();
          for (const [k, v] of Object.entries(res.headers)) if (v !== undefined) h.set(k, Array.isArray(v) ? v.join(', ') : v);
          resolve(new Response(Buffer.concat(chunks), { status: res.statusCode ?? 502, statusText: res.statusMessage ?? '', headers: h }));
        });
      });
      req.setTimeout(timeoutMs, () => req.destroy(new Error(`no response in ${timeoutMs}ms`)));
      req.on('error', reject);
      if (body !== undefined) req.write(body);
      req.end();
    });
}

const longFetch = nodeFetch(1_200_000);
const client = new Ollama({ host: config.ollamaHost, fetch: longFetch });

/**
 * Pull the model when the server does not have it. A locally created model is
 * present without being in a registry. Streamed: a non-streamed pull sends nothing
 * until it ends, so a large one would trip the client's idle timeout mid-download.
 */
export async function ensureModel(model: string): Promise<'present' | 'pulled'> {
  try {
    await client.show({ model });
    return 'present';
  } catch {
    let last = '';
    for await (const p of await client.pull({ model, stream: true })) last = p.status;
    if (last !== 'success') throw new Error(`pull ${model} ended with "${last}"`);
    return 'pulled';
  }
}

/** Percent of the loaded model resident in VRAM, per /api/ps; 0 when it is not loaded. */
export async function offload(model: string): Promise<number> {
  const { models } = await client.ps();
  // /api/ps names every model with its tag (server/modelpath.go), so a name without one means :latest (#658).
  const name = model.includes(':', model.lastIndexOf('/') + 1) ? model : `${model}:latest`;
  const m = models.find((x) => x.name === name || x.model === name);
  return m && m.size ? Math.round((m.size_vram / m.size) * 100) : 0;
}

const layerCountCache = new Map<string, number | undefined>();

/** Total transformer + output layers (`*.block_count + 1`) from /api/show; cached per model. */
export async function totalLayers(model: string): Promise<number | undefined> {
  if (layerCountCache.has(model)) return layerCountCache.get(model);
  try {
    const s = await client.show({ model });
    const raw = s.model_info as unknown;
    const entries: [string, unknown][] = raw instanceof Map ? Array.from(raw.entries()) : Object.entries((raw ?? {}) as Record<string, unknown>);
    const hit = entries.find(([k]) => k.endsWith('.block_count'));
    const blocks = hit ? Number(hit[1]) : NaN;
    const total = Number.isInteger(blocks) && blocks > 0 ? blocks + 1 : undefined;
    layerCountCache.set(model, total);
    return total;
  } catch {
    layerCountCache.set(model, undefined);
    return undefined;
  }
}

/**
 * Load the weights for the named prompt without generating (an empty prompt). The
 * load decides the VRAM reservation, so it carries the same options the prompt's
 * request will -- otherwise the first request reloads the model at a new size.
 */
export async function load(model: string, name: string, opts: GenerateOptions = {}): Promise<void> {
  const options = optionsFor(prompt(name), opts);
  await withLoadRetry(() => client.generate({ model, prompt: '', stream: false, options }));
}

/** Load the weights at the server's default window, with only `options` set. */
export async function loadDefault(model: string, options: GenerateOptions['options'] = {}): Promise<void> {
  await withLoadRetry(() => client.generate({ model, prompt: '', stream: false, options }));
}

/**
 * A raw greedy request for numPredict tokens that returns only how many it decoded, no text,
 * for a test that counts what the server does rather than what the model says (launches.ts).
 * Undefined when the reply carries no count, as when the server cut it.
 */
export async function countedRequest(model: string, prompt: string, numPredict: number): Promise<number | undefined> {
  const r = await client.generate({ model, prompt, raw: true, stream: false, options: { temperature: 0, top_k: 1, seed: 1, num_predict: numPredict } });
  return r.eval_count;
}

/** Release the weights. */
export async function unload(model: string): Promise<void> {
  await client.generate({ model, prompt: '', keep_alive: 0 }).catch(() => {});
}

/**
 * Back-to-back models on the K80 now and then crash a cold load ("llama runner
 * process has terminated"). Retry that one error, 5 tries 8s apart; anything else
 * is the model's.
 */
async function withLoadRetry<T>(f: () => Promise<T>): Promise<T> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await f();
    } catch (e) {
      if (attempt === 5 || !String(e).includes('llama runner process has terminated')) throw e;
      await new Promise((r) => setTimeout(r, 8000));
    }
  }
}

export interface GenerateOptions {
  /** Extra Ollama options, over the prompt's own (e.g. num_ctx, num_batch). */
  options?: Record<string, unknown>;
}

/** A request's options: the prompt's own, with the caller's over them. */
const optionsFor = (p: Prompt, opts: GenerateOptions): Record<string, unknown> => ({ ...p.options, ...(opts.options ?? {}) });

const perSec = (count?: number, ns?: number) => (count && ns ? +(count / (ns / 1e9)).toFixed(2) : 0);

/** The prompt's image or audio clip, base64, for the request's `images` field. */
async function media(p: Prompt): Promise<string[] | undefined> {
  if (!p.media) return undefined;
  return [p.media.kind === 'disc' ? discPng() : (await readFile(p.media.file)).toString('base64')];
}

/** Send the named prompt to `model`, check the reply, and record it in `run` for the judge. */
export async function generate(run: Run, model: string, name: string, opts: GenerateOptions = {}): Promise<Result> {
  const p = prompt(name);
  const options = optionsFor(p, opts);
  const images = await media(p);
  const res: GenerateResponse = await withLoadRetry(() =>
    client.generate({ model, prompt: p.text, stream: false, options, ...(images ? { images } : {}) }),
  );
  const reply: Reply = {
    response: res.response ?? '',
    thinking: res.thinking ?? '',
    doneReason: res.done_reason ?? '',
    evalCount: res.eval_count ?? 0,
  };
  return run.record(model, name, reply, {
    inTokens: res.prompt_eval_count ?? 0,
    outTokens: res.eval_count ?? 0,
    prefillTps: perSec(res.prompt_eval_count, res.prompt_eval_duration),
    decodeTps: perSec(res.eval_count, res.eval_duration),
  });
}

/** The metrics converse() always records. */
type ChatMetrics = Metrics & { rounds: number; maxPrompt: number; saturated: boolean };

/** What the rounds of a tool conversation used; `saturated` when a round reached the context window. */
interface Usage { inTokens: number; outTokens: number; evalNs: number; maxPrompt: number; rounds: number; saturated: boolean }

/** A tool call's arguments as an object; a string is parsed, and one that is not JSON is left empty for the checks to fail. */
function argsOf(raw: unknown): Record<string, unknown> {
  if (typeof raw !== 'string') return (raw ?? {}) as Record<string, unknown>;
  try { return JSON.parse(raw); } catch { return {}; }
}

/** Run each tool call the model asked for: the calls as made, their results, and the messages that carry the results back. */
async function runTools(menu: Menu, asked: NonNullable<Message['tool_calls']>): Promise<{ calls: ToolCall[]; results: ToolResult[]; messages: Message[] }> {
  const calls: ToolCall[] = [];
  const results: ToolResult[] = [];
  const messages: Message[] = [];
  for (const tc of asked) {
    const args = argsOf(tc.function.arguments);
    calls.push({ name: tc.function.name, args });
    const r = await menu.call(tc.function.name, args);
    results.push(r);
    messages.push({ role: 'tool', content: r.content, tool_name: r.name });
  }
  return { calls, results, messages };
}

/**
 * Chat with the menu until the model answers without a tool call or `maxRounds` pass:
 * the answer, when one came, every call and its result, and what the rounds used.
 */
async function toolLoop(model: string, text: string, menu: Menu, options: Record<string, unknown>, maxRounds: number) {
  const numCtx = Number(options.num_ctx ?? 0);
  const messages: Message[] = [{ role: 'user', content: text }];
  const calls: ToolCall[] = [];
  const results: ToolResult[] = [];
  const usage: Usage = { inTokens: 0, outTokens: 0, evalNs: 0, maxPrompt: 0, rounds: 0, saturated: false };
  let answer: ChatResponse | undefined;
  for (let round = 0; round < maxRounds && !answer; round++) {
    const res: ChatResponse = await withLoadRetry(() =>
      client.chat({ model, messages, tools: menu.tools, stream: false, options }),
    );
    usage.rounds++;
    const pe = res.prompt_eval_count ?? 0, ev = res.eval_count ?? 0;
    usage.inTokens += pe; usage.outTokens += ev; usage.evalNs += res.eval_duration ?? 0; usage.maxPrompt = Math.max(usage.maxPrompt, pe);
    // The round's prompt plus its output reached the window: the KV cache filled.
    if (numCtx && pe + ev >= numCtx) usage.saturated = true;
    const asked = res.message.tool_calls ?? [];
    if (asked.length === 0) { answer = res; break; }
    messages.push({ role: 'assistant', content: res.message.content, tool_calls: asked });
    const ran = await runTools(menu, asked);
    calls.push(...ran.calls);
    results.push(...ran.results);
    messages.push(...ran.messages);
  }
  return { answer, calls, results, usage };
}

/**
 * The named prompt with a tool menu: chat, run each tool call against the real
 * server, feed the results back, until the model answers or `maxRounds` pass.
 * The final answer is checked and recorded like any reply, with the tool results
 * as what a grounded judge checks it against. The calls themselves are checked
 * too (toolCalls in check.ts): a tool was called, it exists, its required
 * arguments were given, and it ran without error. A model whose template cannot do tools throws, and the run
 * records the model as failed.
 */
export async function converse(run: Run, model: string, name: string, menu: Menu, opts: GenerateOptions & { maxRounds?: number } = {}): Promise<Result<ChatMetrics>> {
  const p = prompt(name);
  const options = optionsFor(p, opts);
  const maxRounds = opts.maxRounds ?? 5;
  const { answer, calls, results, usage } = await toolLoop(model, p.text, menu, options, maxRounds);
  const { inTokens, outTokens, evalNs, maxPrompt, rounds, saturated } = usage;
  const reply: Reply = {
    response: answer?.message.content ?? '',
    thinking: answer?.message.thinking ?? '',
    doneReason: answer ? answer.done_reason ?? '' : `no answer in ${maxRounds} rounds`,
    evalCount: outTokens,
  };
  return run.record(model, name, reply, { inTokens, outTokens, prefillTps: 0, decodeTps: perSec(outTokens, evalNs), rounds, maxPrompt, saturated }, {
    toolCall: toolCalls(calls, results, menu.required),
    groundedOn: results.map((x) => `${x.name}: ${x.content}`).join('\n'),
  });
}

// ---------------------------------------------------------------------------
// The evidence of a streamed tool conversation, for mcp-eval.ts's graders (#707).

/** The endpoints a tool conversation can take: Ollama's own, and the Anthropic one Claude Code calls. */
const ENDPOINTS = ['/api/chat', '/v1/messages'] as const;
export type Endpoint = (typeof ENDPOINTS)[number];
export const isEndpoint = (v: unknown): v is Endpoint => ENDPOINTS.includes(v as Endpoint);

/** What /api/show reports about how the server builds the model's prompt. */
export interface ModelShow { capabilities: string[]; renderer: string; parser: string; templateHasTools: boolean }

export async function showModel(model: string): Promise<ModelShow> {
  const s = (await client.show({ model })) as Awaited<ReturnType<typeof client.show>> & { renderer?: string; parser?: string };
  return { capabilities: s.capabilities ?? [], renderer: s.renderer ?? '', parser: s.parser ?? '', templateHasTools: /\.Tools\b/.test(s.template ?? '') };
}

/** A tool call as the model asked for it. */
export interface AskedCall { id: string; name: string; arguments: Record<string, unknown> }

/** One round: what the server prefilled and decoded, why it stopped, and what came back. */
export interface Round {
  round: number;
  /** Which user message this round answers: 1 for the prompt, 2 for the follow-up. */
  userTurn: number;
  /** The whole prompt, cached or not: prompt_eval_count on /api/chat, or input_tokens + cache_read_input_tokens on /v1/messages. */
  promptTokens: number;
  /** Prompt tokens served from cache when reported by the API (#709). */
  cachedTokens?: number;
  /** Uncached prompt tokens prefilled by the server when reported by the API (#709). */
  prefilled?: number;
  outputTokens: number;
  doneReason: string;
  content: string;
  thinking: string;
  toolCalls: AskedCall[];
  /** The request failed: no reply came back this round. */
  error?: string;
}

/** A call as it ran on the tool menu. */
export interface CalledTool extends AskedCall { round: number; result: ToolResult }

/** A whole conversation: its rounds, the calls they ran, and the raw stream, one event per line. */
export interface Transcript { rounds: Round[]; calls: CalledTool[]; stream: string[] }

export interface RoundOptions {
  /** Ollama options; /v1/messages carries only the temperature. */
  options: Record<string, unknown>;
  think: boolean;
  maxRounds: number;
  /** Cap each round's output (num_predict / max_tokens). */
  maxTokens?: number;
}

/** One endpoint's side of a conversation: ask with the history so far, then add the turn and its tool results, or a new user message. */
interface Talk {
  ask(): Promise<{ round: Omit<Round, 'round' | 'userTurn'>; lines: string[] }>;
  reply(results: { call: AskedCall; result: ToolResult }[]): void;
  say(text: string): void;
}

/**
 * Ask `texts[0]` on `endpoint`, streamed, and run each tool call on `menu` until the
 * model answers without one; then ask the next text, until none is left or `maxRounds`
 * pass. With no menu, one round with no tools. A failed request ends the conversation
 * as a round with `error`; nothing here throws for what the server did.
 */
export async function toolRounds(model: string, endpoint: Endpoint, texts: string[], menu: Menu | undefined, o: RoundOptions): Promise<Transcript> {
  const talk = endpoint === '/v1/messages' ? messagesTalk(model, texts[0], menu?.tools, o) : chatTalk(model, texts[0], menu?.tools, o);
  const t: Transcript = { rounds: [], calls: [], stream: [] };
  let userTurn = 1;
  for (let round = 1; round <= o.maxRounds; round++) {
    let asked: Awaited<ReturnType<Talk['ask']>>;
    try {
      asked = await talk.ask();
    } catch (e) {
      t.rounds.push({ round, userTurn, promptTokens: 0, outputTokens: 0, doneReason: '', content: '', thinking: '', toolCalls: [], error: errorText(e) });
      break;
    }
    t.rounds.push({ round, userTurn, ...asked.round });
    t.stream.push(...asked.lines);
    if (!menu) break;
    if (asked.round.toolCalls.length === 0) {
      if (userTurn >= texts.length) break;
      talk.say(texts[userTurn++]);
      continue;
    }
    const results: { call: AskedCall; result: ToolResult }[] = [];
    for (const call of asked.round.toolCalls) {
      const result = await menu.call(call.name, call.arguments);
      t.calls.push({ round, ...call, result });
      results.push({ call, result });
    }
    talk.reply(results);
  }
  return t;
}

/** Ollama's chat endpoint, streamed: each chunk is a line of the stream. */
function chatTalk(model: string, text: string, tools: Tool[] | undefined, o: RoundOptions): Talk {
  const messages: Message[] = [{ role: 'user', content: text }];
  let turn: Message = { role: 'assistant', content: '' };
  const options = o.maxTokens ? { ...o.options, num_predict: o.maxTokens } : o.options;
  return {
    async ask() {
      const lines: string[] = [];
      const toolCalls: AskedCall[] = [];
      let content = '', thinking = '', end: ChatResponse | undefined;
      const stream = await withLoadRetry(() =>
        client.chat({ model, messages, ...(tools ? { tools } : {}), stream: true, options, ...(o.think ? { think: true } : {}) }),
      );
      for await (const part of stream) {
        lines.push(JSON.stringify(part));
        content += part.message.content ?? '';
        thinking += part.message.thinking ?? '';
        for (const c of part.message.tool_calls ?? []) toolCalls.push({ id: `call_${toolCalls.length}`, name: c.function.name, arguments: argsOf(c.function.arguments) });
        if (part.done) end = part;
      }
      // The turn goes back as a client sends it: its thinking too, so the renderer decides what to keep.
      turn = { role: 'assistant', content, thinking, tool_calls: toolCalls.map((c) => ({ function: { name: c.name, arguments: c.arguments } })) };
      const doneReason = end ? end.done_reason ?? '' : 'the stream ended without a done chunk';
      const promptTokens = end?.prompt_eval_count ?? 0;
      const cachedTokens = (end as { prompt_eval_cached_count?: number } | undefined)?.prompt_eval_cached_count;
      const prefilled = cachedTokens !== undefined ? Math.max(0, promptTokens - cachedTokens) : undefined;
      return { lines, round: { promptTokens, cachedTokens, prefilled, outputTokens: end?.eval_count ?? 0, doneReason, content, thinking, toolCalls } };
    },
    reply(results) {
      messages.push(turn, ...results.map(({ result }): Message => ({ role: 'tool', content: result.content, tool_name: result.name })));
    },
    say(text) {
      messages.push(turn, { role: 'user', content: text });
    },
  };
}

/** A content block as the stream builds it: thinking, text or tool_use. */
interface Block { index: number; type: string; text: string; thinking: string; signature: string; id: string; name: string; input: string }

/** The Anthropic endpoint Claude Code calls, streamed as server-sent events: each event's data is a line of the stream. */
function messagesTalk(model: string, text: string, tools: Tool[] | undefined, o: RoundOptions): Talk {
  const messages: unknown[] = [{ role: 'user', content: text }];
  const anthropicTools = tools?.map((t) => ({ name: t.function.name, description: t.function.description, input_schema: t.function.parameters }));
  let blocks: Block[] = [];
  const inputOf = (b: Block): Record<string, unknown> => argsOf(b.input || '{}');
  /** The last turn as a client sends it back: its thinking, text and calls. */
  const assistant = () => ({
    role: 'assistant',
    content: blocks.flatMap((b): object[] =>
      b.type === 'thinking' ? [{ type: 'thinking', thinking: b.thinking, signature: b.signature }]
      : b.type === 'text' ? (b.text ? [{ type: 'text', text: b.text }] : [])
      : b.type === 'tool_use' ? [{ type: 'tool_use', id: b.id, name: b.name, input: inputOf(b) }]
      : [],
    ),
  });
  return {
    async ask() {
      const body = JSON.stringify({
        model,
        max_tokens: o.maxTokens ?? 4096,
        stream: true,
        messages,
        ...(o.options.temperature !== undefined ? { temperature: o.options.temperature } : {}),
        ...(anthropicTools ? { tools: anthropicTools } : {}),
        ...(o.think ? { thinking: { type: 'enabled', budget_tokens: 1024 } } : {}),
      });
      const raw = await withLoadRetry(async () => {
        const res = await longFetch(`${config.ollamaHost}/v1/messages`, { method: 'POST', headers: { 'content-type': 'application/json' }, body });
        const out = await res.text();
        if (!res.ok) throw new Error(`/v1/messages answered ${res.status}: ${out.slice(0, 300)}`);
        return out;
      });
      const lines = raw.split('\n').filter((l) => l.startsWith('data:')).map((l) => l.slice(5).trim());
      blocks = [];
      let promptTokens = 0, outputTokens = 0, doneReason = '';
      let cachedTokens: number | undefined;
      let prefilled: number | undefined;
      for (const line of lines) {
        const e = JSON.parse(line);
        if (e.type === 'error') throw new Error(`/v1/messages stream error: ${e.error?.message ?? line}`);
        if (e.type === 'content_block_start') {
          const cb = e.content_block ?? {};
          blocks.push({ index: e.index, type: cb.type, text: '', thinking: '', signature: '', id: cb.id ?? '', name: cb.name ?? '', input: '' });
        } else if (e.type === 'content_block_delta') {
          // The last block opened at this index: a block left open (#605) is not mixed into the next one.
          const b = [...blocks].reverse().find((x) => x.index === e.index);
          const d = e.delta ?? {};
          if (!b) continue;
          if (d.type === 'text_delta') b.text += d.text ?? '';
          else if (d.type === 'thinking_delta') b.thinking += d.thinking ?? '';
          else if (d.type === 'signature_delta') b.signature += d.signature ?? '';
          else if (d.type === 'input_json_delta') b.input += d.partial_json ?? '';
        } else if (e.type === 'message_delta') {
          const uncached = e.usage?.input_tokens ?? 0;
          const cached = typeof e.usage?.cache_read_input_tokens === 'number' ? e.usage.cache_read_input_tokens : undefined;
          cachedTokens = cached;
          promptTokens = uncached + (cached ?? 0);
          prefilled = cached !== undefined ? uncached : undefined;
          outputTokens = e.usage?.output_tokens ?? 0;
          doneReason = e.delta?.stop_reason ?? '';
        }
      }
      const of = (type: string) => blocks.filter((b) => b.type === type);
      return {
        lines,
        round: {
          promptTokens, cachedTokens, prefilled, outputTokens, doneReason,
          content: of('text').map((b) => b.text).join(''),
          thinking: of('thinking').map((b) => b.thinking).join(''),
          toolCalls: of('tool_use').map((b) => ({ id: b.id, name: b.name, arguments: inputOf(b) })),
        },
      };
    },
    reply(results) {
      messages.push(assistant());
      messages.push({ role: 'user', content: results.map(({ call, result }) => ({ type: 'tool_result', tool_use_id: call.id, content: result.content, ...(result.isError ? { is_error: true } : {}) })) });
    },
    say(text) {
      messages.push(assistant(), { role: 'user', content: text });
    },
  };
}
