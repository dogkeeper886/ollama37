/**
 * Every setting the test framework takes from the environment (#702), read here
 * and nowhere else. The workflows and the runner's .env set them; each has its
 * default here. Nothing changes the environment while a test runs, so it is read
 * once.
 */
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { ServerConfig } from './mcp.js';

const env = process.env;
const split = (s: string | undefined) => (s ?? '').split(/\s+/).filter(Boolean);

export const config = {
  /** The server under test. */
  ollamaHost: env.OLLAMA_HOST ?? 'http://localhost:11434',
  /** Its container, whose processes hold its VRAM and whose file holds its launch count. */
  container: env.OLLAMA37_CONTAINER || 'ollama37',
  /** Where the server writes its launch count with GGML_CUDA_LAUNCH_COUNT set. */
  launchFile: env.OLLAMA37_LAUNCH_FILE ?? '/tmp/ollama37-launches',
  /** One die's memory: a K80 die unless set. */
  dieMib: Number(env.OLLAMA37_DIE_MIB ?? 11441),
  /** The prompts and judge questions; another file runs an experiment. */
  promptsFile: env.OLLAMA37_PROMPTS ?? resolve(dirname(fileURLToPath(import.meta.url)), '..', 'prompts.yaml'),
  /** The Schema.org JSON-LD model catalog (#723). */
  catalogFile: env.OLLAMA37_CATALOG ?? resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', 'models.jsonld'),
  /** Runner VRAM ceiling in GiB for long-context spill checks (catalog runs unified across all tiers). */
  maxVramGib: env.OLLAMA37_MAX_VRAM_GIB ? Number(env.OLLAMA37_MAX_VRAM_GIB) : undefined,
  /** GitHub's job summary, which the report is appended to. */
  stepSummary: env.GITHUB_STEP_SUMMARY,
  /** A command to run as the judge agent instead of the bundled Claude one. */
  judgeAgent: env.JUDGE_AGENT,
  /** The ollama server and model the judge agent talks to; unset, it uses Claude. */
  judgeBaseUrl: env.JUDGE_BASE_URL,
  judgeModel: env.JUDGE_MODEL,
  /** Each test's model list, the fallback for --models. */
  modelLists: {
    OLLAMA37_MODELS: env.OLLAMA37_MODELS,
    OLLAMA37_THROUGHPUT_MODELS: env.OLLAMA37_THROUGHPUT_MODELS,
    OLLAMA37_MCP_MODELS: env.OLLAMA37_MCP_MODELS,
  },
};

/** The environment a child process starts from: this one, as the workflow set it. */
export const inheritedEnv = (): NodeJS.ProcessEnv => ({ ...env });

/** The values of the named variables that are set: credentials forwarded to an MCP server. */
const forward = (names: string) =>
  Object.fromEntries(names.split(',').map((n) => n.trim()).filter((n) => env[n]).map((n) => [n, env[n]!]));

/**
 * The server mcp-eval.ts tests: MCP_COMMAND, MCP_ARGS, and the env names in MCP_ENV
 * forwarded to it; default testlink-mcp in docker.
 */
export function mcpServers(): ServerConfig[] {
  return [{
    name: 'server',
    command: env.MCP_COMMAND ?? 'docker',
    args: split(env.MCP_ARGS ?? 'run --rm -i -e TESTLINK_URL -e TESTLINK_API_KEY dogkeeper886/testlink-mcp:latest'),
    env: forward(env.MCP_ENV ?? 'TESTLINK_URL,TESTLINK_API_KEY'),
  }];
}
