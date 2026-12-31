/**
 * Composable per-model test stages (#721): each stage runs on an already-ensured
 * model without unloading it, so pipeline.ts can run multiple checks per load
 * while the four standalone scripts share the exact same stage logic.
 */
import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { converse, countedRequest, generate, load, loadDefault, offload, showModel, toolRounds, totalLayers, unload, type ModelShow } from './ollama.js';
import { launchesText, prompt, promptsFor } from './prompts.js';
import { Menu } from './mcp.js';
import { config, mcpServers } from './config.js';
import { loadCatalog } from './catalog.js';
import { launchCount, loggedPlacement, prefillCounts, serverVram } from './gpu.js';
import { classifyPlacement, fits, inWindow, launches, newTurnOnly, onGpu, placement, schemaErrors, toolsInPrompt, type PlacementKind } from './check.js';
import { sizeOptions } from './args.js';
import { grade } from './graders.js';
import { errorText } from './errors.js';
import type { EvalCase } from './evalcase.js';
import type { Run } from './run.js';
import type { EvalRow, LaunchRow } from './report.js';

const INFER_PROMPT = 'short-answer';
const LAUNCHES_SHORT = 8;
const LAUNCHES_LONG = 30;
const MCP_EVIDENCE = 'results/mcp-eval';
/** A read-only TestLink call: it answers only when TestLink is up and the key is valid. */
const MCP_PROBE = 'list_projects';

/** Last observed log-backed placement for the currently resident model (reused when alreadyLoaded). */
const residentPlacement = new Map<string, PlacementKind>();

/** Inference + VRAM placement + model-specific paths (image, audio, time-tool). Leaves weights resident. */
export async function runInferStage(run: Run, model: string, had?: 'present' | 'pulled'): Promise<void> {
  const since = new Date(Date.now() - 2000);
  const r = await generate(run, model, INFER_PROMPT);
  let vram = serverVram();
  // Placement is not deterministic: now and then a model spills onto one die more
  // than it needs. Reload once before calling it a regression.
  if (!fits(vram, model)) {
    await unload(model);
    await load(model, INFER_PROMPT);
    vram = serverVram();
  }
  const gpu = await offload(model);
  const layers = await totalLayers(model);
  const kind = loggedPlacement(since, layers) ?? classifyPlacement(gpu);
  residentPlacement.set(model, kind);
  r.metrics.gpuPct = gpu;
  r.metrics.vramMib = `${vram.totalMib}/${vram.dies}die`;
  r.metrics.placement = kind;
  Object.assign(r.checks, placement(vram, model, gpu, kind));
  if (had) r.metrics.model = had;
  // Model-specific paths, while the weights are resident.
  for (const name of promptsFor(model)) {
    const p = prompt(name);
    if (p.tools.length) await converse(run, model, name, Menu.local(p.tools));
    else await generate(run, model, name);
  }
}

export interface ThroughputOptions {
  promptName: string;
  numCtx?: number;
  numBatch?: number;
  /** Default-window GPU share already measured while resident; avoids a redundant loadDefault(). */
  defaultGpuBar?: number;
  /** True when the model is already loaded at the default window with no custom options. */
  alreadyLoaded?: boolean;
}

/** Prefill and decode throughput on `promptName`. Leaves weights resident. */
export async function runThroughputStage(run: Run, model: string, opts: ThroughputOptions): Promise<void> {
  const ownCtx = Number(prompt(opts.promptName).options.num_ctx ?? 0) || undefined;
  const numCtx = opts.numCtx ?? ownCtx;
  const options = sizeOptions(numCtx, opts.numBatch);
  const catalogEntry = loadCatalog().byIdentifier.get(model);
  const oversized = catalogEntry !== undefined && config.maxVramGib !== undefined && catalogEntry.memoryGib > config.maxVramGib;
  // A model may keep weights in host RAM by design, as qwen4 keeps its n-gram table (#646), so the GPU share
  // it holds at the server's default window is the bar a long window must keep (#663).
  // Models whose catalog memory requirement exceeds this card's VRAM ceiling spill experts by design (#774),
  // so skip the extra 4k default load and require any GPU residency (gpu > 0) instead of matching a 4k bar.
  let bar = opts.defaultGpuBar ?? 100;
  if (ownCtx && !oversized && opts.defaultGpuBar === undefined) {
    await loadDefault(model, sizeOptions(undefined, opts.numBatch));
    bar = await offload(model);
  }
  // The request that loads a model reserves its compute graph, so the options
  // that size it go on the load, not only on the timed request.
  const hasCustomOptions = Object.keys(options).length > 0;
  const reloading = !opts.alreadyLoaded || hasCustomOptions;
  const since = new Date(Date.now() - 2000);
  if (reloading) {
    await load(model, opts.promptName, { options });
  }
  const r = await generate(run, model, opts.promptName, { options });
  const gpu = await offload(model);
  const vram = serverVram();
  const layers = reloading ? await totalLayers(model) : undefined;
  const kind = (reloading ? loggedPlacement(since, layers) : residentPlacement.get(model)) ?? classifyPlacement(gpu);
  residentPlacement.set(model, kind);
  r.metrics.gpuPct = gpu;
  r.metrics.vramMib = `${vram.totalMib}/${vram.dies}die`;
  r.metrics.placement = kind;
  if (numCtx) r.checks.window = inWindow(r.metrics.inTokens, numCtx);
  if (ownCtx) r.checks.gpu = onGpu(gpu, bar, oversized);
}

async function launchesPerToken(model: string): Promise<number> {
  const text = launchesText();
  await countedRequest(model, text, LAUNCHES_SHORT);
  const c0 = await launchCount();
  const n0 = await countedRequest(model, text, LAUNCHES_SHORT);
  const c1 = await launchCount();
  const n1 = await countedRequest(model, text, LAUNCHES_LONG);
  const c2 = await launchCount();
  if (c1 <= c0 || c2 <= c1) throw new Error(`launch count did not grow (${c0}, ${c1}, ${c2}): runner may have restarted`);
  if (n0 === undefined || n1 === undefined || !Number.isInteger(n0) || !Number.isInteger(n1)) throw new Error(`a reply carried no token count (${n0}, ${n1}): server may have cut it`);
  if (n1 <= n0) throw new Error(`decoded ${n1} tokens on the long request, ${n0} on the short one`);
  return ((c2 - c1) - (c1 - c0)) / (n1 - n0);
}

/** GPU launches per decoded token against `base`, or writing a baseline with `update`. Leaves weights resident. */
export async function runLaunchesStage(model: string, base: number | undefined, update: boolean): Promise<LaunchRow> {
  const measured = Math.round((await launchesPerToken(model)) * 10) / 10;
  const { pass, reason: verdict } = update ? { pass: true, reason: 'baseline written' } : launches(measured, base);
  return { model, measured, baseline: base, verdict, pass };
}

/** A folder name for the model: an uploaded artifact may not hold a colon. */
const folder = (model: string) => model.replace(/[^A-Za-z0-9._-]/g, '_');
const writeJson = (dir: string, file: string, value: unknown) => writeFileSync(join(dir, file), JSON.stringify(value, null, 2) + '\n');

/** Open and probe the MCP server before loading any model. */
export async function openMcpMenu(): Promise<{ menu?: Menu; precondition?: string }> {
  try {
    const menu = await Menu.open(mcpServers());
    const probe = await menu.call(MCP_PROBE, {});
    if (probe.isError) return { menu, precondition: `${MCP_PROBE}: ${probe.content.slice(0, 300)}` };
    return { menu };
  } catch (e) {
    return { precondition: `the MCP server did not start: ${errorText(e)}` };
  }
}

async function runEvalCase(model: string, c: EvalCase, show: ModelShow, all: Menu, numCtx?: number): Promise<EvalRow> {
  const dir = join(MCP_EVIDENCE, folder(model), c.name);
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const menu = c.allowedTools ? all.only(c.allowedTools) : all;
  const window = numCtx ?? c.numCtx;
  const o = { options: { temperature: 0, seed: 0, ...(window ? { num_ctx: window } : {}) }, think: show.capabilities.includes('thinking'), maxRounds: c.maxTurns };

  // A fresh load per case: the cache holds nothing from an earlier case to make a round look cached.
  await unload(model);
  const alone = await toolRounds(model, c.endpoint, [c.prompt], undefined, { ...o, maxRounds: 1, maxTokens: 1 });
  const since = new Date();
  const t = await toolRounds(model, c.endpoint, [c.prompt, ...(c.followUp ? [c.followUp] : [])], menu, o);

  const answered = t.rounds.filter((r) => !r.error);
  const needsLogPrefill = answered.some((r) => r.prefilled === undefined);
  const logPrefilled = needsLogPrefill ? await prefillCounts(since, answered.length) : undefined;
  const rounds = answered.map((r, i) => ({ ...r, prefilled: r.prefilled ?? logPrefilled?.[i] }));
  const reuse = newTurnOnly(rounds);
  const schemaOf = (name: string) => menu.tools.find((x) => x.function.name === name)?.function.parameters ?? {};
  const menuInPrompt = toolsInPrompt(answered[0]?.promptTokens, alone.rounds[0]?.error ? undefined : alone.rounds[0]?.promptTokens, menu.tools.length);
  writeJson(dir, 'show.json', { model, ...show });
  writeJson(dir, 'rounds.json', {
    endpoint: c.endpoint,
    tools: menu.tools.length,
    promptTokensWithoutTools: alone.rounds[0]?.promptTokens,
    withoutToolsError: alone.rounds[0]?.error,
    toolsInPrompt: menuInPrompt,
    newTurnOnly: reuse.pass,
    reuse: reuse.reuse,
    rounds: [...rounds, ...t.rounds.filter((r) => r.error)],
  });
  writeJson(dir, 'tool_calls.json', t.calls.map((x) => ({
    round: x.round,
    name: x.name,
    arguments: x.arguments,
    schemaErrors: schemaErrors(x.arguments, schemaOf(x.name) as Parameters<typeof schemaErrors>[1]),
    isError: x.result.isError,
    result: x.result.content.slice(0, 2000),
  })));
  writeFileSync(join(dir, 'stream.jsonl'), t.stream.join('\n') + '\n');

  const grading = grade(c.graders, dir, t.calls);
  writeJson(dir, 'grading.json', grading);
  process.stderr.write(`  ${c.name}: ${grading.summary.passed}/${grading.summary.total} passed\n`);
  return { model, case: c.name, grading };
}

/** Run every MCP eval case for `model`. Leaves the last case's load for the caller to unload. */
export async function runMcpStage(model: string, cases: EvalCase[], all: Menu, numCtx?: number): Promise<EvalRow[]> {
  const show = await showModel(model);
  const rows: EvalRow[] = [];
  for (const c of cases) rows.push(await runEvalCase(model, c, show, all, numCtx));
  return rows;
}
