/**
 * Focused unit tests for pure CI helpers: unified catalog selection, post-run
 * placement classification, #804 judge truncation formatting, and placement-aware
 * Schema.org release report diffs.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import { selectModels } from './lib/catalog.js';
import { classifyPlacement, placement, replyForJudge } from './lib/check.js';
import { parseLoadPlacement } from './lib/gpu.js';
import { diffReports, ingestArtifacts, renderDiffMarkdown, summarizeReport } from './lib/release-report.js';

test('unified catalog keeps all core models regardless of OLLAMA37_MAX_VRAM_GIB', () => {
  const core = selectModels({ set: 'core' }).map((m) => m.identifier);
  assert.ok(core.includes('ornith-1.5:9b'));
  assert.ok(core.includes('qwen3.8:27b'));
  assert.ok(core.includes('qwen4:35b-a3b-q4_K_M'));
  const explicit = selectModels({ set: 'core', maxVramGib: 11 }).map((m) => m.identifier);
  assert.deepEqual(explicit, ['ornith-1.5:9b']);
});

test('classifyPlacement and placement enforce GPU residency and distinguish vram-fit vs sysram-offload', () => {
  assert.equal(classifyPlacement(100), 'vram-fit');
  assert.equal(classifyPlacement(51), 'sysram-offload');

  const fit = placement({ dies: 1, totalMib: 6500 }, 'ornith-1.5:9b', 100);
  assert.equal(fit.resident.pass, true);
  assert.equal(fit.dies.pass, true);
  assert.match(fit.resident.reason, /100% GPU \(vram-fit\)/);

  const offload = placement({ dies: 1, totalMib: 10100 }, 'qwen3.8:27b', 51);
  assert.equal(offload.resident.pass, true);
  assert.equal(offload.dies.pass, true);
  assert.match(offload.resident.reason, /51% GPU \(sysram-offload\)/);

  const cpuOnly = placement({ dies: 1, totalMib: 200 }, 'qwen3.8:27b', 0);
  assert.equal(cpuOnly.resident.pass, false);
});

test('parseLoadPlacement distinguishes host-pinned encoders/PLE from true layer or expert spill', () => {
  // ornith-1.5:9b on 11 GiB: all 33 layers on GPU, 0 host experts (88% in /api/ps due to mmproj) -> vram-fit
  const goFull = 'time=2026-12-31 level=INFO msg="loading model weights into memory" operation=commit layers="33[ID:GPU-0 Layers:33(0..32)]" host_expert_layers=0 expert_cache="0 B"';
  assert.equal(parseLoadPlacement(goFull, 33), 'vram-fit');

  // qwen3.8:27b on 11 GiB: only 36 of 65 layers fit on GPU -> sysram-offload
  const goPartial = 'time=2026-12-31 level=INFO msg="loading model weights into memory" operation=commit layers="36[ID:GPU-0 Layers:36(29..64)]" host_expert_layers=0 expert_cache="0 B"';
  assert.equal(parseLoadPlacement(goPartial, 65), 'sysram-offload');

  // qwen4 on 22 GiB: all 41 layers on GPU, but 24 host_expert_layers spilled -> sysram-offload
  const goMoeSpill = 'time=2026-12-31 level=INFO msg="loading model weights into memory" operation=commit layers="41[ID:GPU-0 Layers:20(0..19) ID:GPU-1 Layers:21(20..40)]" host_expert_layers=24 expert_cache="0 B"';
  assert.equal(parseLoadPlacement(goMoeSpill, 41), 'sysram-offload');

  // llama.cpp engine: 33/33 offloaded -> vram-fit; 20/33 -> sysram-offload
  assert.equal(parseLoadPlacement('msg=offload library=cuda layers.model=33 layers.offload=33'), 'vram-fit');
  assert.equal(parseLoadPlacement('msg=offload library=cuda layers.model=33 layers.offload=20'), 'sysram-offload');
});

test('replyForJudge marks thinking-only length cutoffs without altering normal replies (#804)', () => {
  const clipped = replyForJudge({
    response: '',
    thinking: 'Thinking Process:\n\n1. Analyze the Request:',
    doneReason: 'length',
    evalCount: 100,
  });
  assert.equal(clipped, 'Thinking Process:\n\n1. Analyze the Request:... (cut here at the 100-token output limit)');

  const answered = replyForJudge({
    response: 'Final summary text.',
    thinking: 'Some reasoning.',
    doneReason: 'length',
    evalCount: 100,
  });
  assert.equal(answered, 'Final summary text.');

  const stopped = replyForJudge({
    response: '',
    thinking: 'Stopped mid thought',
    doneReason: 'stop',
    evalCount: 40,
  });
  assert.equal(stopped, 'Stopped mid thought');
});

test('release-report ingests placement and flags vram-fit to sysram-offload shifts in diffs', () => {
  const baseDoc = ingestArtifacts(
    [{
      test: 'pipeline',
      results: [
        {
          model: 'flint-1.1',
          prompt: 'farewell-summary-64k',
          pass: true,
          metrics: { inTokens: 5000, outTokens: 100, prefillTps: 400, decodeTps: 30, gpuPct: 100, vramMib: '22000/3die', placement: 'vram-fit' },
        },
        {
          model: 'ornith-1.5:35b',
          prompt: 'farewell-summary-64k',
          pass: true,
          metrics: { inTokens: 5000, outTokens: 100, prefillTps: 500, decodeTps: 35, gpuPct: 44, vramMib: '10100/1die', placement: 'sysram-offload' },
        },
      ],
    }],
    { release: 'v2.4.0', runner: 'sm37-sm61', commit: 'aaa1111', datePublished: '2026-12-30T00:00:00Z' },
  );

  const headDoc = ingestArtifacts(
    [{
      test: 'pipeline',
      results: [
        {
          model: 'flint-1.1',
          prompt: 'farewell-summary-64k',
          pass: true,
          metrics: { inTokens: 5000, outTokens: 100, prefillTps: 400, decodeTps: 30, gpuPct: 88, vramMib: '21000/2die', placement: 'sysram-offload' },
        },
        {
          model: 'ornith-1.5:35b',
          prompt: 'farewell-summary-64k',
          pass: true,
          metrics: { inTokens: 5000, outTokens: 100, prefillTps: 500, decodeTps: 35, gpuPct: 100, vramMib: '22000/3die', placement: 'vram-fit' },
        },
      ],
    }],
    { release: 'v2.4.1', runner: 'sm37-sm61', commit: 'bbb2222', datePublished: '2026-12-31T00:00:00Z' },
  );

  const summary = summarizeReport(headDoc);
  assert.equal(summary.get('flint-1.1')?.long64k?.placement, 'sysram-offload');
  assert.equal(summary.get('ornith-1.5:35b')?.long64k?.placement, 'vram-fit');

  const diff = diffReports(baseDoc, headDoc);
  const flint = diff.rows.find((r) => r.model === 'flint-1.1')!;
  const ornith = diff.rows.find((r) => r.model === 'ornith-1.5:35b')!;
  assert.equal(flint.status, 'REGRESSED');
  assert.ok(flint.reasons.some((s) => s.includes('vram-fit → sysram-offload (88%)')));
  assert.equal(ornith.status, 'IMPROVED');

  const md = renderDiffMarkdown(diff);
  assert.match(md, /\| Placement \|/);
  assert.match(md, /vram-fit → \*\*sysram-offload \(88%\)\*\*/);
  assert.match(md, /sysram-offload \(44%\) → vram-fit/);
});
