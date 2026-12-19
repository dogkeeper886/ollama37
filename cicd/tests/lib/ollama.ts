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
 * `generate` and `converse` (the same, with a tool menu) are the only exports
 * that return model text, and they record into a run, which only runTest makes,
 * so every reply is checked and every reply is judged. The client is
 * private. The other calls here produce no model text: pull a missing model,
 * load one (an empty prompt), read its GPU share, unload one.
 */
import { readFile } from 'node:fs/promises';
import http from 'node:http';
import https from 'node:https';
import { Ollama, type ChatResponse, type Fetch, type GenerateResponse, type Message } from 'ollama';
import type { Menu, ToolResult } from './mcp.js';
import { prompt, type Prompt } from './prompts.js';
import { discPng } from './media.js';
import { check, toolCalls, type Reply, type ToolCall } from './check.js';
import type { Metrics, Result, Run } from './run.js';
import { config } from './config.js';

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

const client = new Ollama({ host: config.ollamaHost, fetch: nodeFetch(1_200_000) });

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

/**
 * Load the weights for the named prompt without generating (an empty prompt). The
 * load decides the VRAM reservation, so it carries the same options the prompt's
 * request will -- otherwise the first request reloads the model at a new size.
 */
export async function load(model: string, name: string, opts: GenerateOptions = {}): Promise<void> {
  const options = { ...prompt(name).options, ...(opts.options ?? {}) };
  await withLoadRetry(() => client.generate({ model, prompt: '', stream: false, options }));
}

/** Load the weights at the server's default window, with only `options` set. */
export async function loadDefault(model: string, options: GenerateOptions['options'] = {}): Promise<void> {
  await withLoadRetry(() => client.generate({ model, prompt: '', stream: false, options }));
}

/**
 * A raw greedy request for numPredict tokens that returns only how many it decoded, no text,
 * for a test that counts what the server does rather than what the model says (launches.ts).
 */
export async function countedRequest(model: string, prompt: string, numPredict: number): Promise<number> {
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

const perSec = (count?: number, ns?: number) => (count && ns ? +(count / (ns / 1e9)).toFixed(2) : 0);

/** The prompt's image or audio clip, base64, for the request's `images` field. */
async function media(p: Prompt): Promise<string[] | undefined> {
  if (!p.media) return undefined;
  return [p.media.kind === 'disc' ? discPng() : (await readFile(p.media.file)).toString('base64')];
}

/** Send the named prompt to `model`, check the reply, and record it in `run` for the judge. */
export async function generate(run: Run, model: string, name: string, opts: GenerateOptions = {}): Promise<Result> {
  const p = prompt(name);
  const options = { ...p.options, ...(opts.options ?? {}) };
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
  return run.record({
    model,
    prompt: name,
    judgeName: p.judgeName,
    judgePass: p.judgePass,
    judgeTemplate: p.judge,
    grounded: p.grounded,
    reply,
    check: check(reply, p.expect, p.reject),
    metrics: {
      inTokens: res.prompt_eval_count ?? 0,
      outTokens: res.eval_count ?? 0,
      prefillTps: perSec(res.prompt_eval_count, res.prompt_eval_duration),
      decodeTps: perSec(res.eval_count, res.eval_duration),
    },
  });
}

/** The metrics converse() always records. */
type ChatMetrics = Metrics & { rounds: number; maxPrompt: number; saturated: boolean };

/** What the rounds of a tool conversation used; `saturated` when a round reached the context window. */
interface Usage { inTokens: number; outTokens: number; evalNs: number; maxPrompt: number; rounds: number; saturated: boolean }

/** Run each tool call the model asked for: the calls as made, their results, and the messages that carry the results back. */
async function runTools(menu: Menu, asked: NonNullable<Message['tool_calls']>): Promise<{ calls: ToolCall[]; results: ToolResult[]; messages: Message[] }> {
  const calls: ToolCall[] = [];
  const results: ToolResult[] = [];
  const messages: Message[] = [];
  for (const tc of asked) {
    const raw = tc.function.arguments as unknown;
    let args: Record<string, unknown> = {};
    if (typeof raw === 'string') { try { args = JSON.parse(raw); } catch { /* left empty: the args check fails it */ } }
    else args = (raw ?? {}) as Record<string, unknown>;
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
  const options = { ...p.options, ...(opts.options ?? {}) };
  const maxRounds = opts.maxRounds ?? 5;
  const { answer, calls, results, usage } = await toolLoop(model, p.text, menu, options, maxRounds);
  const { inTokens, outTokens, evalNs, maxPrompt, rounds, saturated } = usage;
  const reply: Reply = {
    response: answer?.message.content ?? '',
    thinking: answer?.message.thinking ?? '',
    doneReason: answer ? answer.done_reason ?? '' : `no answer in ${maxRounds} rounds`,
    evalCount: outTokens,
  };
  const r = run.record({
    model,
    prompt: name,
    judgeName: p.judgeName,
    judgePass: p.judgePass,
    judgeTemplate: p.judge,
    grounded: p.grounded,
    reply,
    check: check(reply, p.expect, p.reject),
    metrics: { inTokens, outTokens, prefillTps: 0, decodeTps: perSec(outTokens, evalNs), rounds, maxPrompt, saturated },
  });
  r.checks.toolCall = toolCalls(calls, results, menu.required);
  r.groundedOn = results.map((x) => `${x.name}: ${x.content}`).join('\n');
  return r;
}
