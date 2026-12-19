/**
 * What the server under test does on the GPU: the VRAM it holds per die (#542),
 * and the count of GPU launches it has dispatched (#660). The only code that
 * reaches its container (OLLAMA37_CONTAINER, default ollama37).
 *
 * Whole-die usage would count another tenant's allocation on a shared host, so
 * VRAM rows are scoped to the server: the PIDs of its container, or -- when no
 * such container runs, as on a host serving from a local binary -- processes
 * named ollama (weaker: a second ollama counts in). Returns nothing on a host
 * without nvidia-smi.
 */
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';

/** One die's memory: a K80 die unless OLLAMA37_DIE_MIB says otherwise. */
export const DIE_MIB = Number(process.env.OLLAMA37_DIE_MIB ?? 11441);

const CONTAINER = process.env.OLLAMA37_CONTAINER || 'ollama37';
const LAUNCH_FILE = process.env.OLLAMA37_LAUNCH_FILE ?? '/tmp/ollama37-launches';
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
