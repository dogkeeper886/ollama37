/**
 * Grade one run of an eval case (#707) the way Claude Code's plugin eval does: each
 * grader passes or fails with its evidence, and the score is the weighted share that
 * passed. Reads only the evidence folder the runner wrote and the calls it made;
 * changes nothing. The shape is skill-creator's grading.json.
 */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import type { Grader, RegexGrader, ToolUsedGrader } from './evalcase.js';
import type { AskedCall } from './ollama.js';

export interface Expectation { id: string; type: string; weight: number; text: string; passed: boolean; evidence: string }
export interface Grading {
  expectations: Expectation[];
  summary: { passed: number; failed: number; total: number; pass_rate: number };
}

const snippet = (s: string) => (s.length > 160 ? `${s.slice(0, 160)}…` : s);

function regex(g: RegexGrader, dir: string): [boolean, string] {
  const file = join(dir, g.path);
  if (!existsSync(file)) return [false, `${g.path} was not written`];
  const found = [...readFileSync(file, 'utf-8').matchAll(g.pattern)];
  const first = found.length ? `found in ${g.path}: ${snippet(found[0][0])}` : `not found in ${g.path}`;
  if (g.match === 'contains') return [found.length > 0, first];
  if (g.match === 'not_contains') return [found.length === 0, first];
  const n = Number(g.match.slice('count:'.length));
  return [found.length === n, `${found.length} match(es) in ${g.path}, ${n} wanted`];
}

function toolUsed(g: ToolUsedGrader, calls: AskedCall[]): [boolean, string] {
  const n = calls.filter((c) => c.name === g.tool && (!g.inputMatch || g.inputMatch.test(JSON.stringify(c.arguments)))).length;
  const wanted = g.max === undefined ? `at least ${g.min}` : `${g.min} to ${g.max}`;
  const made = calls.length ? calls.map((c) => c.name).join(', ') : 'none';
  return [n >= g.min && (g.max === undefined || n <= g.max), `${n} call(s) to ${g.tool}, ${wanted} wanted; calls made: ${made}`];
}

export function grade(graders: Grader[], dir: string, calls: AskedCall[]): Grading {
  const expectations = graders.map((g): Expectation => {
    const [passed, evidence] = g.type === 'regex' ? regex(g, dir) : toolUsed(g, calls);
    return { id: g.id, type: g.type, weight: g.weight, text: g.text, passed, evidence };
  });
  const total = expectations.reduce((s, e) => s + e.weight, 0);
  const won = expectations.filter((e) => e.passed).reduce((s, e) => s + e.weight, 0);
  const passed = expectations.filter((e) => e.passed).length;
  return {
    expectations,
    summary: { passed, failed: expectations.length - passed, total: expectations.length, pass_rate: total ? +(won / total).toFixed(4) : 0 },
  };
}
