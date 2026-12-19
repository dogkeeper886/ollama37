/**
 * Eval cases in Claude Code's plugin eval schema 1.1 (#707), as mcp-eval.ts runs them:
 *
 *   evals/<case>/
 *     case.yaml          schema_version "1.1", name (the folder's), expected_outcome
 *     prompt.md          frontmatter (tags, runs, max_turns, allowed_tools, env) + the prompt
 *     graders/NN-*.md    frontmatter (type, weight, the type's options) + what it asserts
 *
 * Only what this runner honours is accepted. An unknown key, a grader type it does
 * not grade, or `runs` other than 1 is an error, so a case never passes on a setting
 * that was silently ignored. A grader file with no frontmatter is skipped, as the
 * schema says.
 */
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { parse } from 'yaml';
import { isEndpoint, type Endpoint } from './ollama.js';

/** Passes when the pattern is found (contains), absent (not_contains), or found N times (count:N) in an evidence file. */
export interface RegexGrader { id: string; type: 'regex'; weight: number; text: string; pattern: RegExp; match: string; path: string }
/** Passes when the named tool was called between min and max times, with arguments matching input_match. */
export interface ToolUsedGrader { id: string; type: 'tool_used'; weight: number; text: string; tool: string; inputMatch?: RegExp; min: number; max?: number }
export type Grader = RegexGrader | ToolUsedGrader;

export interface EvalCase {
  name: string;
  expectedOutcome: string;
  prompt: string;
  tags: string[];
  /** Rounds of the conversation (the schema's max_turns). */
  maxTurns: number;
  /** The tools the menu offers; all of them when unset. */
  allowedTools?: string[];
  endpoint: Endpoint;
  /** The context window; /v1/messages cannot set one. */
  numCtx?: number;
  /** A second user message, sent once the model answers the prompt. */
  followUp?: string;
  graders: Grader[];
}

type Fields = Record<string, unknown>;

function only(fields: Fields, allowed: string[], where: string): void {
  const unknown = Object.keys(fields).filter((k) => !allowed.includes(k));
  if (unknown.length) throw new Error(`${where}: unknown key(s) ${unknown.join(', ')}; this runner reads only ${allowed.join(', ')}`);
}

/** Leading `---` YAML frontmatter and the Markdown after it; no frontmatter gives undefined. */
function frontmatter(text: string, where: string): { fields?: Fields; body: string } {
  const m = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/.exec(text);
  if (!m) return { body: text.trim() };
  const fields = parse(m[1]) ?? {};
  if (typeof fields !== 'object' || Array.isArray(fields)) throw new Error(`${where}: frontmatter is not a mapping`);
  return { fields, body: m[2].trim() };
}

const strings = (v: unknown, where: string): string[] => {
  if (!Array.isArray(v) || !v.every((x) => typeof x === 'string')) throw new Error(`${where} must be a list of names`);
  return v;
};

const count = (v: unknown, where: string, fallback: number): number => {
  if (v === undefined) return fallback;
  if (!Number.isInteger(v) || (v as number) < 0) throw new Error(`${where} must be a whole number, got ${JSON.stringify(v)}`);
  return v as number;
};

/** A grader's pattern; global for regex (every match is counted), not for input_match (one test per call). */
function regexOf(source: unknown, flags: unknown, where: string, global: boolean): RegExp {
  if (typeof source !== 'string' || !source) throw new Error(`${where}: needs a pattern`);
  const f = (flags === undefined ? '' : String(flags)).replace('g', '');
  try {
    return new RegExp(source, global ? f + 'g' : f);
  } catch (e) {
    throw new Error(`${where}: ${(e as Error).message}`);
  }
}

function grader(file: string): Grader | undefined {
  const { fields, body } = frontmatter(readFileSync(file, 'utf-8'), file);
  if (!fields) return undefined;
  const id = file.replace(/^.*\//, '').replace(/\.md$/, '');
  const weight = fields.weight === undefined ? 1 : Number(fields.weight);
  if (!(weight > 0)) throw new Error(`${file}: weight must be above 0`);
  const text = body || id;
  if (fields.type === 'regex') {
    only(fields, ['type', 'weight', 'pattern', 'flags', 'match', 'target'], file);
    const match = fields.match === undefined ? 'contains' : String(fields.match);
    if (!/^(contains|not_contains|count:\d+)$/.test(match)) throw new Error(`${file}: match must be contains, not_contains or count:N`);
    const target = fields.target as Fields | undefined;
    if (!target || target.source !== 'file' || typeof target.path !== 'string') throw new Error(`${file}: target must be { source: file, path: <evidence file> }`);
    return { id, type: 'regex', weight, text, pattern: regexOf(fields.pattern, fields.flags, file, true), match, path: target.path };
  }
  if (fields.type === 'tool_used') {
    only(fields, ['type', 'weight', 'tool', 'input_match', 'min', 'max'], file);
    if (typeof fields.tool !== 'string') throw new Error(`${file}: needs a tool`);
    const inputMatch = fields.input_match === undefined ? undefined : regexOf(fields.input_match, '', file, false);
    const max = fields.max === undefined ? undefined : count(fields.max, `${file}: max`, 0);
    return { id, type: 'tool_used', weight, text, tool: fields.tool, inputMatch, min: count(fields.min, `${file}: min`, 1), max };
  }
  throw new Error(`${file}: grader type ${JSON.stringify(fields.type)} is not one this runner grades (regex, tool_used)`);
}

export function loadCase(dir: string): EvalCase {
  const name = dir.replace(/\/+$/, '').replace(/^.*\//, '');
  const cfg = (parse(readFileSync(join(dir, 'case.yaml'), 'utf-8')) ?? {}) as Fields;
  only(cfg, ['schema_version', 'name', 'description', 'expected_outcome', 'tags'], `${dir}/case.yaml`);
  if (cfg.schema_version !== '1.1') throw new Error(`${dir}/case.yaml: schema_version must be the string "1.1"`);
  if (cfg.name !== name) throw new Error(`${dir}/case.yaml: name ${JSON.stringify(cfg.name)} must be the folder's, "${name}"`);

  const { fields = {}, body } = frontmatter(readFileSync(join(dir, 'prompt.md'), 'utf-8'), `${dir}/prompt.md`);
  only(fields, ['tags', 'runs', 'max_turns', 'allowed_tools', 'env'], `${dir}/prompt.md`);
  if (!body) throw new Error(`${dir}/prompt.md: the prompt is empty`);
  const maxTurns = count(fields.max_turns, `${dir}/prompt.md: max_turns`, 10);
  if (maxTurns < 1) throw new Error(`${dir}/prompt.md: max_turns must be at least 1`);
  // Temperature 0 and seed 0 make a repeat run the same run, so one is all a case gets.
  if (count(fields.runs, `${dir}/prompt.md: runs`, 1) !== 1) throw new Error(`${dir}/prompt.md: runs must be 1`);
  const env = (fields.env ?? {}) as Fields;
  only(env, ['EVAL_ENDPOINT', 'EVAL_NUM_CTX', 'EVAL_FOLLOW_UP'], `${dir}/prompt.md env`);
  if (!isEndpoint(env.EVAL_ENDPOINT)) throw new Error(`${dir}/prompt.md: env.EVAL_ENDPOINT must name an endpoint, got ${JSON.stringify(env.EVAL_ENDPOINT)}`);
  const numCtx = env.EVAL_NUM_CTX === undefined ? undefined : Number(env.EVAL_NUM_CTX);
  if (numCtx !== undefined && !(Number.isInteger(numCtx) && numCtx > 0)) throw new Error(`${dir}/prompt.md: env.EVAL_NUM_CTX must be a positive integer`);
  if (env.EVAL_FOLLOW_UP !== undefined && !(typeof env.EVAL_FOLLOW_UP === 'string' && env.EVAL_FOLLOW_UP.trim())) throw new Error(`${dir}/prompt.md: env.EVAL_FOLLOW_UP must be a message`);

  const graderDir = join(dir, 'graders');
  const graders = existsSync(graderDir)
    ? readdirSync(graderDir).filter((f) => f.endsWith('.md')).sort().flatMap((f) => grader(join(graderDir, f)) ?? [])
    : [];
  if (graders.length === 0) throw new Error(`${dir}: a case needs at least one grader in graders/`);

  return {
    name,
    expectedOutcome: String(cfg.expected_outcome ?? '').trim(),
    prompt: body,
    tags: [...strings(cfg.tags ?? [], `${dir}/case.yaml tags`), ...strings(fields.tags ?? [], `${dir}/prompt.md tags`)],
    maxTurns,
    allowedTools: fields.allowed_tools === undefined ? undefined : strings(fields.allowed_tools, `${dir}/prompt.md allowed_tools`),
    endpoint: env.EVAL_ENDPOINT,
    numCtx,
    followUp: env.EVAL_FOLLOW_UP as string | undefined,
    graders,
  };
}

/** Every case under `root`: each folder holding a case.yaml or a prompt.md. */
export function loadCases(root: string): EvalCase[] {
  const dirs = readdirSync(root).map((d) => join(root, d)).filter((d) => statSync(d).isDirectory() && (existsSync(join(d, 'case.yaml')) || existsSync(join(d, 'prompt.md')))).sort();
  if (dirs.length === 0) throw new Error(`no eval cases under ${root}`);
  return dirs.map(loadCase);
}
