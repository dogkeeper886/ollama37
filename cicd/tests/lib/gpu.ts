/**
 * What the server under test does on the GPU: the VRAM it holds per die (#542),
 * the count of GPU launches it has dispatched (#660), and the prompt tokens each
 * request prefilled, from its log (#707). The only code that reaches its container
 * (OLLAMA37_CONTAINER, default ollama37).
 *
 * Whole-die usage would count another tenant's allocation on a shared host, so
 * VRAM rows are scoped to the server: the PIDs of its container, or -- when no
 * such container runs, as on a host serving from a local binary -- processes
 * named ollama (weaker: a second ollama counts in). Returns nothing on a host
 * without nvidia-smi.
 */
import { execFileSync, spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import type { PlacementKind } from './check.js';
import { config } from './config.js';

const { container: CONTAINER, launchFile: LAUNCH_FILE } = config;
const run = (cmd: string, args: string[]) => execFileSync(cmd, args, { encoding: 'utf-8', stdio: ['ignore', 'pipe', 'pipe'] });

export interface DieUsage { dies: number; totalMib: number }

export function serverVram(): DieUsage {
  let rows: string[][];
  try {
    rows = run('nvidia-smi', ['--query-compute-apps=gpu_uuid,pid,used_memory,process_name', '--format=csv,noheader,nounits'])
      .split('\n').map((l) => l.split(',').map((c) => c.trim())).filter((c) => c.length === 4);
  } catch {
    return { dies: 0, totalMib: 0 };
  }
  let pids: Set<string> | undefined;
  try {
    pids = new Set(run('docker', ['top', CONTAINER, '-eo', 'pid']).split('\n').slice(1).map((l) => l.trim()).filter(Boolean));
  } catch {
    pids = undefined; // no such container: fall back to the process name
  }
  const mine = rows.filter((c) => (pids ? pids.has(c[1]) : /ollama/.test(c[3])));
  return { dies: new Set(mine.map((c) => c[0])).size, totalMib: mine.reduce((s, c) => s + Number(c[2]), 0) };
}

/**
 * The launch count the server writes with GGML_CUDA_LAUNCH_COUNT set
 * (cicd/scripts/launch-count.sh on): inside its container, or on this host when no
 * container runs.
 */
function readLaunchCount(): number {
  let text: string;
  try {
    text = execFileSync('docker', ['exec', CONTAINER, 'cat', LAUNCH_FILE], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
  } catch {
    if (!existsSync(LAUNCH_FILE)) throw new Error(`no launch count in container ${CONTAINER} or at ${LAUNCH_FILE}: run the server with GGML_CUDA_LAUNCH_COUNT set`);
    text = readFileSync(LAUNCH_FILE, 'utf8');
  }
  return Number(text.trim());
}

/** The launch count once it stops moving: a request may answer before its last graph is counted. */
export async function launchCount(): Promise<number> {
  let last = readLaunchCount();
  for (;;) {
    await new Promise((r) => setTimeout(r, 500));
    const now = readLaunchCount();
    if (now === last) return now;
    last = now;
  }
}

/** Each `completion` line's prefill_tokens in the container's log since `since`, in order (docs/server-log-metrics.md). */
function loggedPrefills(since: Date): number[] | undefined {
  const r = spawnSync('docker', ['logs', '--since', since.toISOString(), CONTAINER], { encoding: 'utf8' });
  if (r.status !== 0) return undefined;
  return `${r.stdout}${r.stderr}`.split('\n').filter((l) => /\bmsg="?completion\b/.test(l))
    .map((l) => Number(/\bprefill_tokens=(\d+)/.exec(l)?.[1] ?? NaN));
}

/**
 * Parse the last model-load placement line emitted by ollama37 in `logText`:
 * - Go engine (`llm/server.go`): `operation=commit layers="N[...]" host_expert_layers=M`
 * - llama.cpp engine (`llm/memory.go`): `msg=offload ... layers.model=M layers.offload=N`
 * Distinguishes true layer/expert sys-RAM spill from host-pinned encoders/PLE/n-gram tables (#684).
 */
export function parseLoadPlacement(logText: string, totalLayers?: number): PlacementKind | undefined {
  let result: PlacementKind | undefined;
  for (const line of logText.split('\n')) {
    const goMatch = /operation=commit\b.*\blayers="?(\d+)\[.*?\bhost_expert_layers=(\d+)/.exec(line);
    if (goMatch) {
      const placed = Number(goMatch[1]);
      const hostExperts = Number(goMatch[2]);
      if (hostExperts > 0 || (totalLayers !== undefined && placed < totalLayers)) {
        result = 'sysram-offload';
      } else {
        result = 'vram-fit';
      }
      continue;
    }
    const llamaMatch = /\bmsg="?offload\b.*\blayers\.model=(\d+)\s+layers\.offload=(\d+)/.exec(line);
    if (llamaMatch) {
      const modelLayers = Number(llamaMatch[1]);
      const offloaded = Number(llamaMatch[2]);
      result = offloaded < modelLayers ? 'sysram-offload' : 'vram-fit';
    }
  }
  return result;
}

/**
 * True post-run layer/expert placement from the container's load log since `since`.
 * Returns undefined when the container log is unavailable or no load occurred since `since`.
 */
export function loggedPlacement(since: Date, totalLayers?: number): PlacementKind | undefined {
  const r = spawnSync('docker', ['logs', '--since', since.toISOString(), CONTAINER], { encoding: 'utf8' });
  if (r.status !== 0) return undefined;
  return parseLoadPlacement(`${r.stdout}${r.stderr}`, totalLayers);
}

/**
 * The prompt tokens the server actually prefilled for each of the last `requests`
 * requests since `since`: the API counts the whole prompt, cached or not (#466), so
 * only its log tells what the cache saved. Waits up to 5 s for a request's line to
 * land. undefined without the container, or when the lines do not match the requests.
 */
export async function prefillCounts(since: Date, requests: number): Promise<number[] | undefined> {
  for (let waited = 0; ; waited += 500) {
    const lines = loggedPrefills(since);
    if (!lines) return undefined;
    if (lines.length >= requests || waited >= 5000) {
      const last = lines.slice(-requests);
      return last.length === requests && last.every(Number.isInteger) ? last : undefined;
    }
    await new Promise((r) => setTimeout(r, 500));
  }
}
