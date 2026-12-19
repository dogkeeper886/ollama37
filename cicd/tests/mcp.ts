/**
 * mcp: can each model drive a real MCP server's tools -- pick the right one from a
 * menu, pass valid arguments, and answer from what it returned (#542)?
 *
 *   npx tsx mcp.ts [--models "a b"] [--num-ctx N] [--num-batch N] [--output results/mcp.json]
 *
 * The tool-call prompt and its grounded judge come from prompts.yaml. A wrong
 * answer is a failure here: the judge asks whether the answer uses the tool
 * result, and the calls themselves are checked (a tool called, known, given its
 * required arguments, run without error).
 *
 * Servers are configuration (the runner's .env or the environment):
 *   MCP_COMMAND / MCP_ARGS     the server under test   (default: testlink-mcp in docker)
 *   MCP_ENV                    comma-separated env names forwarded to it (default TESTLINK_URL,TESTLINK_API_KEY)
 *   MCP_DISTRACTOR_COMMAND / MCP_DISTRACTOR_ARGS   an optional second server whose tools
 *                              join the menu as distractors (e.g. npx @playwright/mcp@latest)
 */
import { converse, ensureModel, load, unload } from './lib/ollama.js';
import { intArg, modelsArg, sizeOptions } from './lib/args.js';
import { forEachModel, runTest } from './lib/run.js';
import { Menu } from './lib/mcp.js';
import { mcpServers } from './lib/config.js';
import { windowFilled } from './lib/check.js';

const PROMPT = 'tool-call';
const servers = mcpServers();

const numCtx = intArg('num-ctx');
const numBatch = intArg('num-batch');
const options = sizeOptions(numCtx, numBatch);

process.exit(await runTest('mcp', async (run) => {
  const menu = await Menu.open(servers);
  process.stderr.write(`menu: ${menu.tools.length} tool(s) from ${servers.map((s) => s.name).join(' + ')}\n`);
  try {
    await forEachModel(run, modelsArg('OLLAMA37_MCP_MODELS'), async (model) => {
      await ensureModel(model);
      await load(model, PROMPT, { options });
      const r = await converse(run, model, PROMPT, menu, { options });
      if (r.metrics.saturated) r.checks.window = windowFilled(r.metrics.maxPrompt);
      await unload(model);
    });
  } finally {
    await menu.close();
  }
}));
