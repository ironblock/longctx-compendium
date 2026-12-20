#!/usr/bin/env node
// Holds assets/ceiling.js to arithmetic done by hand, one case per kind of
// attention the page models, and proves tools/check-ceilings.mjs can fail.
// The expected figures below are written out from the model configs, not
// computed by the code under test.
//
//   node tools/test-ceilings.mjs

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { MODELS } from '../assets/models.js';
import * as C from '../assets/ceiling.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
let failed = 0;
const near = (name, got, want, tol = 1e-9) => {
  const ok = got != null && Math.abs(got - want) <= Math.abs(want) * tol;
  if (!ok) failed++;
  console.log(`${ok ? '✓' : '✗'} ${name}${ok ? '' : ` -- got ${got}, want ${want}`}`);
};
const same = (name, got, want) => {
  const ok = got === want;
  if (!ok) failed++;
  console.log(`${ok ? '✓' : '✗'} ${name}${ok ? '' : ` -- got ${got}, want ${want}`}`);
};
const unit = (bw, extra = {}) => ({ memoryBandwidthGBs: bw, memoryGB: 80, formats: { fp16: 'native', bf16: 'native' }, compute: { values: { fp16: 100, bf16: 100 } }, ...extra });

// Llama 3.1 8B, FP16, empty context: every weight but the untied input
// embedding (128,256 x 4,096) is read once per token.
{
  const bytes = (8030261248 - 128256 * 4096) * 2;
  near('Llama 3.1 8B: decode bytes skip the untied embedding', C.decodeBytesPerStep(MODELS.llama31_8b, { bpw: 16, depth: 0 }).total, bytes);
  near('Llama 3.1 8B: 1 TB/s decode ceiling', C.decodeCeiling(MODELS.llama31_8b, unit(1000), { bpw: 16, depth: 0 }).tps, 1e12 / bytes);
}

// Qwen3-32B, Q8_0 weights, F16 cache, 32K deep, on a 3090's 936 GB/s:
// 64 full-attention layers x 8 KV heads x 128 x (K and V) x 2 bytes per position.
const q32 = MODELS.qwen3_32b;
const q32Weights = ((32.8e9 - 151936 * 5120) * 8.5) / 8;
const q32KvPerPos = 64 * 8 * 128 * 2 * 2;
{
  near('Qwen3-32B: KV per token', C.kvBytesPerToken(q32), q32KvPerPos);
  near('Qwen3-32B: decode at 32K on 936 GB/s', C.decodeCeiling(q32, unit(936), { bpw: 8.5, depth: 32768 }).tps, 936e9 / (q32Weights + q32KvPerPos * 32768));
  // Two streams: weights once, each stream's own cache.
  near('Qwen3-32B: two-stream aggregate', C.decodeCeiling(q32, unit(936), { bpw: 8.5, depth: 32768, streams: 2, basis: 'aggregate' }).tps, (2 * 936e9) / (q32Weights + 2 * q32KvPerPos * 32768));
  // Tensor parallel over 4 cards draws on all four cards' bandwidth; a layer split on one.
  near('Qwen3-32B: 4-way tensor parallel', C.decodeCeiling(q32, unit(936), { cards: 4, mode: 'tensor', bpw: 8.5, depth: 32768 }).tps, (4 * 936e9) / (q32Weights + q32KvPerPos * 32768));
  near('Qwen3-32B: 4-way layer split', C.decodeCeiling(q32, unit(936), { cards: 4, mode: 'layer', bpw: 8.5, depth: 32768 }).tps, 936e9 / (q32Weights + q32KvPerPos * 32768));
  // Prefill, one token appended at 32K: 2 FLOPs per read weight, plus
  // 4 x 64 heads x 128 per attended position on each of 64 layers.
  const flops = 2 * (32.8e9 - 151936 * 5120) + 4 * 64 * 128 * 64 * 32768;
  near('Qwen3-32B: prefill FLOPs per appended token at 32K', C.prefillFlopsPerToken(q32, 32768), flops);
  near('Qwen3-32B: BF16 prefill ceiling at 100 TFLOPS', C.prefillCeiling(q32, unit(936), { formatKey: 'bf16', depth: 32768 }).tps, 100e12 / flops);

  // A card with no matrix units is bounded by its fastest shader rate, here
  // 53 TOPS of dot-product INT8 against 26.5 TFLOPS of packed FP16.
  const absent = Object.fromEntries(['tf32', 'bf16', 'fp16', 'fp8', 'fp6', 'fp4', 'int8', 'int4'].map(f => [f, 'absent']));
  const noMatrix = unit(1024, { formats: absent, compute: { values: { 'fp16:vector': 26.5, 'int8:vector': 53 } } });
  const vec = C.prefillCeiling(q32, noMatrix, { formatKey: 'q4_k_m', depth: 32768 });
  near('No matrix units: Q4_K_M prefill bounded by the fastest vector rate', vec.tps, 53e12 / flops);
  const vecOk = vec.precision.vector === true && vec.precision.precision === 'int8' && !vec.precision.unofficial;
  if (!vecOk) failed++;
  console.log(`${vecOk ? '✓' : '✗'} No matrix units: the bound says it is a vector INT8 rate`);
  // The same bound from a figure the vendor never published says so.
  const derived = C.prefillCeiling(q32, { ...noMatrix, compute: { ...noMatrix.compute, unofficial: ['int8:vector'] } }, { formatKey: 'q4_k_m', depth: 32768 });
  const offOk = derived.precision.unofficial === true && derived.tps === vec.tps;
  if (!offOk) failed++;
  console.log(`${offOk ? '✓' : '✗'} An unofficial vector rate still bounds, and says it is unofficial`);
  // An unofficial figure the ceiling does not use leaves the label alone.
  const other = C.prefillCeiling(q32, unit(936, { compute: { values: { fp16: 100, bf16: 100 }, unofficial: ['fp16'] } }), { formatKey: 'bf16', depth: 32768 });
  const otherOk = other.precision.unofficial !== true && other.tps != null;
  if (!otherOk) failed++;
  console.log(`${otherOk ? '✓' : '✗'} An unofficial figure the ceiling does not rest on is not reported`);
  // A card with a matrix path but no rating for it must not fall back: its
  // matrix units may beat the vector rate, so no bound is the honest answer.
  const unrated = unit(1024, { formats: { ...absent, fp16: 'native' }, compute: { values: { 'fp16:vector': 26.5 } } });
  const none = C.prefillCeiling(q32, unrated, { formatKey: 'bf16', depth: 32768 }).tps;
  if (none != null) failed++;
  console.log(`${none == null ? '✓' : '✗'} Unrated matrix path: no vector fallback${none == null ? '' : ` -- got ${none}`}`);
}

// Gemma 4 31B at 128K, F16: 10 full layers of 4 KV heads x 512 with keys equal
// to values (one tensor), 50 sliding layers of 16 x 256 (K and V) held for
// only their 1,024-token window.
{
  const full = 10 * 4 * 512 * 1 * 2 * 131072;
  const slide = 50 * 16 * 256 * 2 * 2 * 1024;
  near('Gemma 4 31B: KV held at 128K', C.kvBytesAt(MODELS.gemma4_31b, 131072), full + slide);
}

// GLM-4.7-Flash: multi-head latent attention caches 512 + 64 values per
// position on each of 47 layers, once, whatever the head count.
{
  near('GLM-4.7-Flash: MLA cache per token', C.kvBytesPerToken(MODELS.glm47_flash), 47 * (512 + 64) * 2);
  // Under 4-way tensor parallel every card holds the whole latent.
  const g = MODELS.glm47_flash;
  const f = C.fit(g, { memoryGB: 32 }, { cards: 4, mode: 'tensor', bpw: 4.83, depth: 262144 });
  near('GLM-4.7-Flash: latent copied to each of 4 cards', f.kv, 4 * 47 * 576 * 2 * 262144);
}

// Qwen3.8-27B: 48 Gated DeltaNet layers each hold 48 value heads of a
// 128 x 128 FP32 state; only the 16 full-attention layers grow with depth.
{
  const m = MODELS.qwen38_27b;
  near('Qwen3.8-27B: recurrent state', C.recurrentStateBytes(m), 48 * 48 * 128 * 128 * 4);
  near('Qwen3.8-27B: KV per token at q8_0', C.kvBytesPerToken(m, 'q8_0'), 16 * 4 * 256 * 2 * (34 / 32));
}

// Draft weights and lookup tables. An MTP head adds its weights at the main
// bits per weight; a drafter adds its weights and its own (windowed) cache; a
// lookup table stays out of GPU memory unless placed there.
{
  const m = MODELS.qwen38_27b;
  const args = { cards: 1, mode: 'single', bpw: 4.83, depth: 131072 };
  const base = C.fit(m, { memoryGB: 32 }, args);
  const mtp = C.draftFor('qwen38_27b', 'mtp');
  const withMtp = C.fit(m, { memoryGB: 32 }, { ...args, draft: mtp });
  near('Qwen3.8-27B: MTP head adds its weights', withMtp.need - base.need, (424699392 * 4.83) / 8);
  const d = C.draftFor('qwen38_27b', 'drafter');
  const withDrafter = C.fit(m, { memoryGB: 32 }, { ...args, draft: d });
  // Five sliding layers, 8 KV heads of 128, keys and values, F16, a 2,048-position window.
  near('Qwen3.8-27B: DFlash2 drafter adds weights and a windowed cache', withDrafter.need - base.need, (1924404480 * 4.83) / 8 + 5 * 8 * 128 * 2 * 2 * 2048);
  same('no draft when speculation is off', C.draftFor('qwen38_27b', 'off'), null);
  same('a model with no MTP head says so', C.draftFor('qwen3_coder_next_80b_a3b', 'mtp').missing, 'no MTP head in the checkpoint');
  same('a model with no drafter says so', C.draftFor('qwen38_flash_next', 'drafter').missing, 'no drafter recorded');
  const f = MODELS.qwen38_flash_next;
  const ff = C.fit(f, { memoryGB: 96 }, { ...args, depth: 4096 });
  near('Flash-Next: n-gram table goes to host RAM, in BF16', ff.host, (51200245792 * 16) / 8);
  // 125,743,653,763: the decode pass's tensors in the headers (the card rounds to 125B).
  near('Flash-Next: and stays out of GPU memory', ff.weights, (125743653763 * 4.83) / 8);
}

// Active from the headers: what is outside the routed experts plus the
// router's share of them. gpt-oss-120b: 116,829,156,672 in all, 114,701,598,720
// routed, 4 of 128 a token. Less the 579M-parameter input embedding that is
// 5.13B, OpenAI's "5.1B active"; the page used to take the embedding off twice.
{
  const g = MODELS.gpt_oss_120b;
  near('gpt-oss-120b: active from the headers', g.params.active, 116829156672 - 114701598720 + (114701598720 * 4) / 128);
  near('gpt-oss-120b: read a token, less the input embedding', C.readParams(g), 116829156672 - 114701598720 + (114701598720 * 4) / 128 - g.params.inputEmbedding);
}

// Lookup-table placement. Host RAM costs decode and prefill nothing; GPU
// memory adds the table to the fit; an SSD adds the read time that outlasts the
// layers before the table, and caps prefill at IOPS / rows per token. The drive
// here is made up so the arithmetic is by hand: 50 us at QD1, 1M IOPS peak.
{
  const f = MODELS.qwen38_flash_next;
  const unit = { memoryBandwidthGBs: 1000, memoryGB: 96, compute: { values: { fp16: 400 } }, formats: { fp16: 'native' } };
  const drive = { randomRead: { qd1Iops: 20000, peakIops: 1e6 } };
  const args = { cards: 1, mode: 'single', bpw: 4.83, depth: 4096 };
  const free = C.decodeCeiling(f, unit, args);
  const T = 1 / free.tps;
  near('a drive at 20,000 QD1 IOPS takes 50 us a read', C.driveLatency(drive), 50e-6);
  near('16 rows together: one latency, then 16 at the peak rate', C.driveReadSeconds(16, drive, 'together'), 50e-6 + 16 / 1e6);
  near('16 rows one at a time: a latency each', C.driveReadSeconds(16, drive, 'serial'), 16 * 50e-6);
  same('Flash-Next reads 16 rows a token', C.lookupRowsPerToken(f), 16);

  const ram = C.tablePlan(f, { place: 'ram' });
  same('host RAM: decode is not penalized', C.decodeCeiling(f, unit, { ...args, table: ram }).tps, free.tps);
  same('host RAM: prefill is not penalized', C.prefillCeiling(f, unit, { formatKey: 'fp16', depth: 4096, table: ram }).tps, C.prefillCeiling(f, unit, { formatKey: 'fp16', depth: 4096 }).tps);
  same('host RAM: GPU memory is not charged', C.fit(f, unit, { ...args, table: ram }).need, C.fit(f, unit, args).need);
  same('a 128 GB host holds the BF16 table (95.4 GiB + 8 GiB)', C.tablePlan(f, { place: 'ram', hostGB: 128 }).host.holds, true);
  same('a 64 GB host does not', C.tablePlan(f, { place: 'ram', hostGB: 64 }).host.holds, false);
  same('no host chosen: no verdict', C.tablePlan(f, { place: 'ram' }).host.holds, null);

  const gpu = C.tablePlan(f, { place: 'gpu', bits: 8 });
  near('GPU memory at 8 bits: the fit grows by 51.2 GB', C.fit(f, unit, { ...args, table: gpu }).need - C.fit(f, unit, args).need, 51200245792);
  near('4.5-bit copy: 28.8 GB', C.lookupBytes(f, 4.5), (51200245792 * 4.5) / 8);
  near('bits above what ships are ignored', C.lookupBytes(f, 32), (51200245792 * 16) / 8);

  const ssd = C.tablePlan(f, { place: 'ssd', drive });
  const d = C.decodeCeiling(f, unit, { ...args, table: ssd });
  const window = T / 48;
  near('SSD: the window is the one layer before layer 2', d.ssd.window, window);
  near('SSD: decode pays what outlasts the window, rows together', d.tps, 1 / (T + Math.max(0, 66e-6 - window)));
  near('SSD: and one at a time', d.ssd.serialTps, 1 / (T + Math.max(0, 800e-6 - window)));
  const p = C.prefillCeiling(f, unit, { formatKey: 'fp16', depth: 4096, table: ssd });
  near('SSD: prefill cap is IOPS / 16', p.ssd.cap, 1e6 / 16);
  near('SSD: one at a time, 1 / (16 x 50 us)', p.ssd.serialCap, 1 / (16 * 50e-6));
  near('SSD: prefill is the lower of compute and the cap', p.tps, Math.min(p.ssd.computeTps, 1e6 / 16));
  const bare = { ...f, lookupReads: undefined };
  same('no read pattern recorded: the cost is not guessed', C.decodeCeiling(bare, unit, { ...args, table: C.tablePlan(bare, { place: 'ssd', drive }) }).ssd.unknown, 'rows per token not recorded');
  same('and the ceiling is left as it is', C.decodeCeiling(bare, unit, { ...args, table: C.tablePlan(bare, { place: 'ssd', drive }) }).tps, free.tps);
}

// Routed experts in host RAM. A made-up MoE model with round numbers: 100B
// weights at 8 bits, 10B read a token, 90B of routed experts over 10 layers
// (9 GB a layer), 5 of 100 experts a token; no cache. One 40 GB card at
// 1,000 GB/s holds 39 GiB = 41,875,931,136 bytes; the host reads at 100 GB/s.
{
  const m = { label: 'test MoE', params: { total: 100e9, active: 10e9 }, layers: 10, layerTypes: { full_attention: 0 }, heads: 1, kvHeads: 1, headDim: 1, moe: { experts: 100, expertsPerToken: 5, layers: 10, routed: 90e9 } };
  const card = { memoryBandwidthGBs: 1000, memoryGB: 40, formats: {}, compute: { values: {} } };
  const host = { bandwidthGBs: 100 };
  const args = { bpw: 8, depth: 0 };
  const gpuOnly = C.decodeCeiling(m, { ...card, memoryGB: 200 }, args).tps;
  near('GPU only: 10 GB a token at 1,000 GB/s', gpuOnly, 100);

  const all = { place: 'cpu', host, hostGB: 128 };
  const fa = C.fit(m, card, { ...args, experts: all });
  near('all on the CPU: the GPU holds the other 10 GB', fa.need, 10e9);
  same('and every layer is the CPU\'s', fa.experts.cpuLayers, 10);
  near('the CPU reads 5/100 of 90 GB = 4.5 GB a token', C.routedReadParams(m), 4.5e9);
  near('decode: 5.5 GB at 1,000 GB/s + 4.5 GB at 100 GB/s = 50.5 ms', C.decodeCeiling(m, card, { ...args, experts: all }).tps, 1 / (5.5e-3 + 45e-3));

  const over = { place: 'overflow', host, hostGB: 64 };
  const fo = C.fit(m, card, { ...args, experts: over });
  same('overflow: 31.9 GB spare holds 3 layers of 9 GB', fo.experts.gpuLayers, 3);
  near('so the GPU holds 10 + 27 GB', fo.need, 37e9);
  near('and the host 63 GB of experts', fo.hostRam.experts, 63e9);
  same('which a 64 GB host does not hold (56 GiB after 8 GiB)', fo.hostRam.holds, false);
  same('and a 128 GB host does', C.fit(m, card, { ...args, experts: { ...over, hostGB: 128 } }).hostRam.holds, true);
  // The GPU's three layers of routed experts (1.35 GB a token) can run while the
  // CPU reads its 3.15 GB, so the ceiling is 5.5 ms + max(1.35, 31.5) ms.
  const od = C.decodeCeiling(m, card, { ...args, experts: over });
  near('decode: 5.5 ms on the GPU, then the larger of 1.35 and 31.5 ms', od.tps, 1 / (5.5e-3 + 31.5e-3));
  near('taking turns: 6.85 GB on the GPU + 3.15 GB on the CPU = 38.35 ms', od.cpu.serialTps, 1 / (6.85e-3 + 31.5e-3));
  same('overflow with room for everything is the GPU-only ceiling', C.decodeCeiling(m, { ...card, memoryGB: 200 }, { ...args, experts: over }).tps, gpuOnly);
  same('experts in GPU memory change nothing', C.decodeCeiling(m, { ...card, memoryGB: 200 }, { ...args, experts: { place: 'gpu', host } }).tps, gpuOnly);
  // A shared expert (1 GB here) overlaps the CPU's routed experts too.
  const sh = { ...m, moe: { ...m.moe, sharedParams: 1e9 } };
  near('all on the CPU with a shared expert: 4.5 ms + max(1, 45) ms', C.decodeCeiling(sh, card, { ...args, experts: all }).tps, 1 / (4.5e-3 + 45e-3));
  const blind = C.decodeCeiling(m, card, { ...args, experts: { place: 'cpu' } });
  same('no host bandwidth: no ceiling, rather than a guess', blind.tps, null);
  same('and it says why', blind.cpu.unknown, 'no host memory bandwidth recorded');
  same('two cards hold two more layers', C.fit(m, card, { ...args, cards: 2, mode: 'tensor', experts: over }).experts.gpuLayers, Math.floor((2 * 39 * 2 ** 30 - 10e9) / 9e9));

  // Prefill: a batch copies the CPU-held experts to the GPU over the host link
  // (25 GB/s each way here). FP8 at 1,000 TFLOPS over 2 x 10B FLOPs a token
  // computes 50,000 tokens/sec; copying 90 GB per 4,096 tokens allows 1,137.8.
  {
    const fast = { ...card, hostGBs: 25, formats: { fp8: 'native' }, compute: { values: { fp8: 1000 } } };
    const f8 = C.fit(m, fast, { ...args, experts: all });
    const p = C.prefillCeiling(m, fast, { formatKey: 'fp8', depth: 0, experts: f8.experts });
    near('prefill: compute alone allows 50,000', p.cpu.computeTps, 50000);
    near('prefill: 4,096 x 25 GB/s / 90 GB', p.tps, (4096 * 25e9) / 90e9);
    near('and 512-token batches, 142', p.cpu.smallCap, (512 * 25e9) / 90e9);
    near('two cards copy over two links', C.prefillCeiling(m, fast, { cards: 2, formatKey: 'fp8', depth: 0, experts: f8.experts }).cpu.cap, (4096 * 50e9) / 90e9);
    same('no expert on the CPU: no cap', C.prefillCeiling(m, fast, { formatKey: 'fp8', depth: 0, experts: { ...f8.experts, cpuLayers: 0, hostBytes: 0 } }).cpu, undefined);
    same('no host link recorded: says so', C.prefillCeiling(m, { ...fast, hostGBs: null }, { formatKey: 'fp8', depth: 0, experts: f8.experts }).cpu.unknown, 'no host link recorded for this card');
    // The expected turn copies experts for each 512-token batch (llama.cpp's
    // n_ubatch), or each turn when it is shorter, not the ceiling's 4,096.
    const turn = n => C.turnCeiling(m, fast, { ...args, kvK: 'f16', kvV: 'f16', newTokens: n, outTokens: 100, formatKey: 'fp8', experts: f8.experts });
    near('turn: experts copied once a 512-token batch', turn(4096).prefillCopySeconds, 90e9 / (512 * 25e9));
    near('turn: once for a 100-token turn', turn(100).prefillCopySeconds, 90e9 / (100 * 25e9));
    near('turn: compute kept apart from the copies', turn(4096).prefillComputeTps, 50000);
  }

  // Lookup tables in host RAM share the host with the experts.
  const lk = { ...m, params: { ...m.params, lookup: 10e9, lookupBits: 16 } };
  const shared = C.fit(lk, card, { ...args, experts: { ...over, hostGB: 64 }, table: C.tablePlan(lk, { place: 'ram' }) });
  near('the host holds 63 GB of experts + 20 GB of table', shared.hostRam.need, 83e9);
}

// Qwen3-30B-A3B from its headers: 48 layers x 128 experts x 3 x 2,048 x 768.
{
  const m = MODELS.qwen3_30b_a3b;
  near('Qwen3-30B-A3B: routed experts', m.moe.routed, 48 * 128 * 3 * 2048 * 768);
  near('Qwen3-30B-A3B: 8 of 128 read a token', C.routedReadParams(m), 48 * 8 * 3 * 2048 * 768);
}

// Inkling 2 Mini runs layers 6-17 three times a token. Its 24 layers of weights
// make 48 layer passes: 4 + 2 x 2 = 8 full-attention passes and 20 + 2 x 10 = 40
// sliding ones, each holding its own cache of 8 KV heads x 128 (K and V). The
// weights are stored once but read on every pass: 3,138,028,032 active for one
// pass, plus two more passes of the loop's 1,119,888,384, less the 463,159,296
// input embedding. Routed experts are 128 x 3 x 2,304 x 1,152 a layer, 8 of 128
// read on each of 48 passes.
{
  const m = MODELS.inkling2_mini;
  near('Inkling 2 Mini: KV per token, 8 full passes', C.kvBytesPerToken(m), 8 * 8 * 128 * 2 * 2);
  near('Inkling 2 Mini: KV held at 128K', C.kvBytesAt(m, 131072), 8 * 4096 * 131072 + 40 * 4096 * 1024);
  near('Inkling 2 Mini: weights a token reads', C.readParams(m), 3138028032 + 2 * 1119888384 - 463159296);
  near('Inkling 2 Mini: routed experts', m.moe.routed, 24 * 128 * 3 * 2304 * 1152);
  near('Inkling 2 Mini: routed weights a token reads, 48 passes', C.routedReadParams(m), 48 * 8 * 3 * 2304 * 1152);
  near('Inkling 2 Mini: FLOPs per token at an empty context', C.prefillFlopsPerToken(m, 0), 2 * (3138028032 + 2 * 1119888384 - 463159296));
  // Stored once: the fit counts 26.07B weights, not three copies of the loop.
  const f = C.fit(m, { memoryGB: 24 }, { bpw: 8, depth: 0 });
  near('Inkling 2 Mini: weights held once', f.weights, 26070385152);
}

// A turn on a made-up full-attention model: 10B weights read a token at 8 bits,
// 10 layers of 10 heads x 100 (K and V), 1,000 GB/s and 100 FP16 TFLOPS. 2,000
// new tokens on a 100,000-token cache prefill at their mean depth of 101,000:
// 2 x 10e9 + 10 x 4 x 10 x 100 x 101,000 = 24.04 GFLOPs a token, 0.4808 s in
// all. 1,000 output tokens decode at their mean depth of 102,500: 10 GB of
// weights + 10 x 2 x 10 x 100 x 2 bytes x 102,500 = 4.1 GB of cache, 14.1 s.
{
  const m = { label: 'test dense', params: { total: 10e9, active: 10e9 }, layers: 10, layerTypes: { full_attention: 10 }, heads: 10, kvHeads: 10, headDim: 100 };
  const t = C.turnCeiling(m, unit(1000), { bpw: 8, depth: 100000, newTokens: 2000, outTokens: 1000, formatKey: 'bf16' });
  near('turn: first token at the mean depth of the new tokens', t.ttft, 2000 / (100e12 / (2e10 + 40000 * 101000)));
  near('turn: output at the mean depth of the output', t.write, 1000 * (14.1e9 / 1000e9));
  near('turn: the two together', t.seconds, t.ttft + t.write);
}

// Expected figures. Five hand-made lines: card A runs model X twice (decode
// shares 0.4 and 0.6 on one line, 0.5 on the other: votes 0.5 and 0.5) and
// model Y once (0.3); card B, same generation, once (0.7); a two-card rig of A
// once (0.2). A speculative reading and an aggregate one must not count.
// First tokens on cache hits: 0.6 s and 1.0 s against floors of 0.1 s, so the
// fixed cost is the median of 0.5 and 0.9, 0.7 s.
{
  const E = await import('../assets/expected.js');
  const units = { A: { id: 'A', arch: 'g' }, B: { id: 'B', arch: 'g' }, Z: { id: 'Z', arch: 'h' } };
  const dec = (ratio, extra = {}) => ({ metric: 'decode', ratio, streams: 1, ceiling: {}, ...extra });
  const pre = ratio => ({ metric: 'prefill', ratio, ceiling: {} });
  const hit = (value, floor) => ({ metric: 'ttft', cache: 'hit', value, ceiling: { seconds: floor } });
  const line = (id, unit, count, model, points) => ({ id, model, rig: { units: [{ unit, count }] }, points });
  const lines = [
    line('a1', 'A', 1, 'X', [dec(0.4), dec(0.6), dec(2, { ceiling: { speculative: true } }), dec(0.01, { streams: 4, basis: 'aggregate' }), pre(0.1), hit(0.6, 0.1)]),
    line('a2', 'A', 1, 'X', [dec(0.5), pre(0.3), hit(1.0, 0.1)]),
    line('a3', 'A', 1, 'Y', [dec(0.3)]),
    line('b1', 'B', 1, 'X', [dec(0.7), pre(0.5)]),
    line('a4', 'A', 2, 'X', [dec(0.2), pre(0.05)]),
  ];
  const I = E.efficiencyIndex(lines, units);
  near('expected: the fixed cost is the median first-token overhead', I.fixed.seconds, 0.7);
  const ax = E.efficiencyFor(I, { unit: units.A, model: 'X', cards: 1 });
  same('expected: this card with this model is used first', ax.decode.level, 'model');
  near('expected: one vote a line, then the median', ax.decode.share, 0.5);
  same('expected: drafted and aggregate readings do not count', ax.decode.readings, 3);
  near('expected: prefill from the same lines', ax.prefill.share, 0.2);
  const ay = E.efficiencyFor(I, { unit: units.A, model: 'Q', cards: 1 });
  same('expected: an untested model falls back to the card', ay.decode.level, 'unit');
  near('expected: the card is the median of its lines', ay.decode.share, 0.5);
  const b = E.efficiencyFor(I, { unit: units.B, model: 'Q', cards: 1 });
  same('expected: one line on the card is too few; the generation answers', b.decode.level, 'arch');
  near('expected: the generation is the median of its one-card lines', b.decode.share, 0.5);
  const z = E.efficiencyFor(I, { unit: units.Z, model: 'X', cards: 1 });
  same('expected: no card or generation evidence borrows from every one-card line', z.decode.level, 'ledger');
  const az2 = E.efficiencyFor(I, { unit: units.A, model: 'X', cards: 2 });
  near('expected: a split rig is compared only with split rigs', az2.decode.share, 0.2);
  const zz2 = E.efficiencyFor(I, { unit: units.Z, model: 'X', cards: 2 });
  same('expected: one split line is enough for the ledger level', zz2.decode.level, 'ledger');
  const t = { prefillTps: 1000, decodeTps: 100 };
  const x = E.expectedTurn(t, ax, { newTokens: 2000, outTokens: 500 });
  near('expected turn: fixed cost plus the new tokens at the scaled prefill', x.ttft, 0.7 + 2000 / (1000 * 0.2));
  near('expected turn: the reply at the scaled decode', x.write, 500 / (100 * 0.5));
  same('expected turn: none without a share', E.expectedTurn(t, { decode: null, prefill: ax.prefill, fixed: I.fixed }, { newTokens: 1, outTokens: 1 }), null);
  // Copies over the host link are added after the scaled compute, not scaled
  // with it: 4,000 tokens/sec of compute at 20% is 800, then 1 ms of copies a
  // token; a 10 ms decode step at 50% is 20 ms, then 1 ms of misses.
  const tc = { prefillTps: 1000, prefillComputeTps: 4000, prefillCopySeconds: 0.001, decodeTps: 1 / 0.011, decodeLinkSeconds: 0.001 };
  const xc = E.expectedTurn(tc, ax, { newTokens: 2000, outTokens: 500 });
  near('expected turn: prefill pays the copy after the scaled compute', xc.prefillTps, 1 / (1 / 800 + 1 / 1000));
  near('expected turn: decode pays the misses after the scaled step', xc.decodeTps, 1 / (0.01 / 0.5 + 0.001));
}

// A card on the same die as another (a Max-Q edition) uses that card's lines
// after its own and before its generation's. S has no lines; its sibling A has
// model X at 0.5 and 0.5 and model Y at 0.3; card B of the same generation 0.7.
{
  const E = await import('../assets/expected.js');
  const A = { id: 'A', arch: 'g', label: 'Card A' };
  const B = { id: 'B', arch: 'g' };
  const S = { id: 'S', arch: 'g', sameChipAs: 'A' };
  const dec = ratio => ({ metric: 'decode', ratio, streams: 1, ceiling: {} });
  const line = (id, unit, model, points) => ({ id, model, rig: { units: [{ unit, count: 1 }] }, points });
  const I = E.efficiencyIndex([line('a1', 'A', 'X', [dec(0.5)]), line('a2', 'A', 'X', [dec(0.5)]), line('a3', 'A', 'Y', [dec(0.3)]), line('b1', 'B', 'X', [dec(0.7)])], { A, B, S });
  const sx = E.efficiencyFor(I, { unit: S, model: 'X', cards: 1 }).decode;
  same('same chip: the sibling running this model comes before the generation', `${sx.level} ${sx.lines} ${sx.via}`, 'chip-model 2 Card A');
  near('same chip: its median', sx.share, 0.5);
  same('same chip: then the sibling running anything', E.efficiencyFor(I, { unit: S, model: 'Z', cards: 1 }).decode.level, 'chip');
  same('same chip: a card with no link skips the level', E.efficiencyFor(I, { unit: { id: 'T', arch: 'g' }, model: 'X', cards: 1 }).decode.level, 'arch');
}

// Prefill shares are shares of a rate at the precision the engine multiplied
// in. Card C rates INT8 at 200 and FP16 at 100: an INT8 line at 10% reached 20
// tera-ops, an FP16 line at 30% reached 30. Against INT8 they are 10% and 15%;
// against FP16, 20% and 30%. Card D has no INT8 rating, so its FP16 line cannot
// be converted to INT8 and drops out there.
{
  const E = await import('../assets/expected.js');
  const C2 = { id: 'C', arch: 'g', compute: { values: { int8: 200, fp16: 100 } } };
  const D = { id: 'D', arch: 'g', compute: { values: { fp16: 100 } } };
  const pre = (ratio, opsKey) => ({ metric: 'prefill', ratio, ceiling: { opsKey } });
  const line = (id, unit, points) => ({ id, model: 'X', rig: { units: [{ unit, count: 1 }] }, points });
  const I = E.efficiencyIndex([line('c1', 'C', [pre(0.1, 'int8')]), line('c2', 'C', [pre(0.3, 'fp16')]), line('d1', 'D', [pre(0.4, 'fp16')])], { C: C2, D });
  const asInt8 = E.efficiencyFor(I, { unit: C2, model: 'X', cards: 1, precision: 'int8' });
  near('precision: an FP16 share is converted to INT8 through the throughput it reached', asInt8.prefill.share, (0.1 + 0.15) / 2);
  same('precision: the conversion is counted', asInt8.prefill.converted, 1);
  near('precision: and the other way', E.efficiencyFor(I, { unit: C2, model: 'X', cards: 1, precision: 'fp16' }).prefill.share, (0.2 + 0.3) / 2);
  near('precision: without a target precision shares stand as recorded', E.efficiencyFor(I, { unit: C2, model: 'X', cards: 1 }).prefill.share, 0.2);
  const dInt8 = E.efficiencyFor(I, { unit: D, model: 'X', cards: 1, precision: 'int8' });
  same('precision: a card with no rating there cannot vote; its generation answers', `${dInt8.prefill.level} ${dInt8.prefill.lines}`, 'arch 2');
}

// A checkpoint that mixes widths records the bytes a step reads, and the
// decode ceiling uses them instead of one width: 9.89 GB of weights on four
// V100s (3,600 GB/s) at an empty context, plus Flash-Next's recurrent state.
{
  const m = MODELS.qwen38_flash_next;
  const v100 = unit(900, { memoryGB: 32 });
  const state = C.recurrentStateBytes(m);
  near('mixed checkpoint: bytes per step set the ceiling', C.decodeCeiling(m, v100, { cards: 4, mode: 'tensor', bpw: 4.5, depth: 0, weightBytes: 9885434880 }).tps, 3600e9 / (9885434880 + state));
  const line = { model: 'qwen38_flash_next', rig: { units: [{ unit: 'v', count: 4 }] }, parallel: { mode: 'tensor' }, quant: { format: 'x', key: 'w4a16', readPerToken: { bytes: 9885434880, source: 'x' } } };
  const c = C.ceilingFor(line, { metric: 'decode', depth: 0, streams: 1, basis: 'per-stream' }, { v: v100 });
  near('a line with bytes per step and no width still gets a ceiling', c.tps, 3600e9 / (9885434880 + state));
  // On a card with FP16 matrix units and no BF16 ones (Turing), that is FP16.
  const turing = unit(624, { formats: { fp16: 'native', bf16: 'absent' }, compute: { values: { fp16: 119.4 } } });
  same('W4A16 multiplies in 16-bit: FP16 on Turing', C.prefillCeiling(m, turing, { formatKey: 'w4a16', depth: 0 }).precision.precision, 'fp16');
}

// Qwen3.8-Flash-Next's sparse full-attention layers store every position but
// read at most 2,048 of them a step. Their indexers keep one 128-value key per
// 4 positions (64 B at F16), and every step scans all of them.
{
  const m = MODELS.qwen38_flash_next;
  // Keys are counted at 1Cat-vLLM's FP4 rows (68 B a 128-value key) when the cache
  // is wider: 68 / 4 = 17 B a position, at F16 and at Q8_0 alike.
  const index = 68 / 4;
  near('Flash-Next: cache stored at 128K', C.kvBytesAt(m, 131072), 12 * (2 * 256 * 2 * 2 + index) * 131072);
  near('Flash-Next: cache read at 128K', C.kvReadBytesAt(m, 131072), 12 * (2 * 256 * 2 * 2 * 2048 + index * 131072));
  near('Flash-Next: index keys at Q8_0 stay at 17 B', C.kvBytesAt(m, 4096, 'q8_0') - C.kvBytesAt(m, 0, 'q8_0'), 12 * (2 * 256 * 2 * (34 / 32) + 17) * 4096);
  // ExLlamaV3's nominal 4-bit cache (0.5 B a value) is narrower: 128 x 0.5 / 4 = 16 B.
  near('Flash-Next: index keys in a narrower cache take its width', C.kvBytesAt(m, 4096, '4bit') - C.kvBytesAt(m, 0, '4bit'), 12 * (2 * 256 * 2 * 0.5 + 16) * 4096);
  // Tensor parallel copies the one-head index keys to every card.
  const args = { bpw: 4, depth: 131072, kvK: 'f16' };
  const unit = { memoryGB: 1000 };
  const one = C.fit(m, unit, { ...args, cards: 1 });
  const four = C.fit(m, unit, { ...args, cards: 4, mode: 'tensor' });
  near('Flash-Next: TP4 copies KV twice and index keys four times', four.kv, 12 * 131072 * (2 * 256 * 2 * 2 * 2 + index * 4));
  near('Flash-Next: one card holds the cache once', one.kv, C.kvBytesAt(m, 131072));
  // The indexer scores every key with each of its 4 heads: 2 x 4 x 128 FLOPs per key.
  const appended = C.prefillFlopsPerToken(m, 131072);
  const noIndex = C.prefillFlopsPerToken({ ...m, sparse: { budget: 2048 } }, 131072);
  near('Flash-Next: indexer FLOPs per appended token at 128K', appended - noIndex, (12 * 2 * 4 * 128 * 131072) / 4);
}

// The sparse layers' cache in host RAM. Flash-Next at F16: 12 layers x 2,048 B
// a position (2 KV heads x 256 x K and V x 2 B), 17 B of index key a position;
// 32,768 positions a layer stay in GPU memory. The host link is 25 GB/s.
{
  const m = MODELS.qwen38_flash_next;
  const kvPos = 2 * 256 * 2 * 2;
  const host = { place: 'host', hostGB: 64 };
  const card = unit(1000, { hostGBs: 25 });
  const args = { bpw: 4, depth: 131072, kvK: 'f16' };

  // Misses: Strata's 2080 Ti run, less one fill of its 32,768-cell pool
  // (3.09 GiB pinned for 262,144 cells, so 395.52 MiB): at 128,000, 4.38% of
  // reads missed and 606 MiB came from RAM; at 250,000, 5.75% and 825 MiB.
  const pool = (3.09 * 1024) / 8;
  const steady128 = 0.0438 * (1 - pool / 606);
  const steady250 = 0.0575 * (1 - pool / 825);
  near('steady misses at 128,000: 1.52%', steady128, 0.01521, 1e-3);
  near('steady misses at 250,000: 2.99%', steady250, 0.02993, 1e-3);
  same('hit share up to the cache size: every read', C.sparseHitRate(4096), 1);
  same('hit share at 32K: every read (the pool fill is not a steady cost)', C.sparseHitRate(32768), 1);
  near('hit share at 128,000', C.sparseHitRate(128000), 1 - steady128);
  near('hit share at 64K: log-interpolated from none at 32K', C.sparseHitRate(65536), 1 - (steady128 * Math.log(2)) / Math.log(128000 / 32768));
  near('hit share past 250,000: held at the last point', C.sparseHitRate(1048576), 1 - steady250);

  const g = C.fit(m, card, args);
  const h = C.fit(m, card, { ...args, sparseKv: host });
  near('host cache: GPU memory keeps 32K positions a layer and every index key', h.kv, 12 * (kvPos * 32768 + 17 * 131072));
  near('host cache: the host holds every position once (3 GiB)', h.hostRam.kv, 3 * 2 ** 30);
  near('host cache: the host check adds the lookup table in host RAM', h.hostRam.need, h.hostRam.kv + h.hostRam.tables);
  same('host cache: a 64 GB host cannot also hold the 102 GB table', h.hostRam.holds, false);
  near('host cache: GPU memory needed falls by what moved', g.need - h.need, 12 * kvPos * (131072 - 32768));
  same('host cache: shallower than the cache, nothing leaves GPU memory', C.fit(m, card, { ...args, depth: 16384, sparseKv: host }).kv, g.kv * (16384 / 131072));
  // The table in BF16 is 51,200,245,792 x 2 B = 95.37 GiB. A 104 GB host keeps
  // 96 GiB after its 8 GiB reserve: the table alone, but not the table and the
  // 3 GiB cache. A 107 GB host (99 GiB) holds both.
  const h104 = C.fit(m, card, { ...args, sparseKv: { ...host, hostGB: 104 } }).hostRam;
  near('host size: the table is 95.37 GiB', h104.tables, 51200245792 * 2);
  same('host size: 96 GiB holds the table alone', h104.tables <= h104.have, true);
  same('host size: but not the table and the cache', h104.holds, false);
  same('host size: 99 GiB holds both', C.fit(m, card, { ...args, sparseKv: { ...host, hostGB: 107 } }).hostRam.holds, true);
  near('host size: two streams, two copies of the cache', C.fit(m, card, { ...args, streams: 2, sparseKv: host }).hostRam.kv, 6 * 2 ** 30);

  // Decode: a step selects 2,048 positions a layer, 48 MiB, and fetches the misses.
  const selected = 12 * kvPos * 2048;
  const miss = steady128 + ((steady250 - steady128) * Math.log(131072 / 128000)) / Math.log(250000 / 128000);
  const base = C.decodeCeiling(m, card, args).tps;
  const d = C.decodeCeiling(m, card, { ...args, sparseKv: host });
  near('decode: hit share at 131,072', d.hostKv.hit, 1 - miss);
  near('decode: the misses cross the link after the step', d.tps, 1 / (1 / base + (miss * selected) / 25e9));
  near('decode: every read from host RAM', d.hostKv.allMissTps, 1 / (1 / base + selected / 25e9));
  near('decode: two streams fetch twice the misses', C.decodeCeiling(m, card, { ...args, streams: 2, sparseKv: host }).hostKv.seconds, (2 * miss * selected) / 25e9);
  const at32 = { ...args, depth: 32768 };
  same('decode at 32K: nothing to fetch', C.decodeCeiling(m, card, { ...at32, sparseKv: host }).hostKv, null);
  same('decode at 32K: the ceiling is unchanged', C.decodeCeiling(m, card, { ...at32, sparseKv: host }).tps, C.decodeCeiling(m, card, at32).tps);
  // Four cards, tensor parallel: each holds one of the two KV heads (copied
  // twice) and fetches its own misses, half the bytes, over its own link.
  const t4 = { ...args, cards: 4, mode: 'tensor' };
  near('decode TP4: each card fetches its head over its own link', C.decodeCeiling(m, card, { ...t4, sparseKv: host }).hostKv.seconds, (miss * selected * 0.5) / 25e9);
  near('decode layer split: one card at a time fetches its layers', C.decodeCeiling(m, card, { ...args, cards: 2, mode: 'layer', sparseKv: host }).hostKv.seconds, (miss * selected) / 25e9);

  // Prefill: each batch stages the rows outside the cache, once a layer.
  const staged = 12 * kvPos * (131072 - 32768);
  const p = C.prefillCeiling(m, card, { formatKey: 'bf16', depth: 131072, sparseKv: host, kvK: 'f16' });
  near('prefill: staging 4,096-token batches allows 4,096 x 25 GB/s / staged bytes', p.hostKv.cap, (4096 * 25e9) / staged);
  near('prefill: 512-token batches', p.hostKv.smallCap, (512 * 25e9) / staged);
  near('prefill: the ceiling is the lower of compute and staging', p.tps, Math.min(p.hostKv.computeTps, p.hostKv.cap));
  near('prefill TP4: two copies over four links', C.prefillCeiling(m, card, { cards: 4, mode: 'tensor', formatKey: 'bf16', depth: 131072, sparseKv: host, kvK: 'f16' }).hostKv.cap, (4096 * 4 * 25e9) / (staged * 2));
  near('prefill cold: the mean over a 128K prompt stages (P - 32K)^2 / 2P rows', C.prefillCeiling(m, card, { formatKey: 'bf16', depth: 131072, cold: true, sparseKv: host, kvK: 'f16' }).hostKv.cap, (4096 * 25e9) / (12 * kvPos * (98304 ** 2 / 262144)));
  same('prefill: inside the cache, nothing to stage', C.prefillCeiling(m, card, { formatKey: 'bf16', depth: 32768, sparseKv: host, kvK: 'f16' }).hostKv, undefined);

  // A turn of 4,096 new tokens at 128K stages at its mean depth, 133,120, once
  // for its one 4,096-token chunk.
  const turn = C.turnCeiling(m, card, { ...args, kvV: 'f16', newTokens: 4096, outTokens: 1024, formatKey: 'bf16', sparseKv: host });
  near('turn: the staging time a token, kept apart for the expected turn', turn.prefillCopySeconds, (12 * kvPos * (133120 - 32768)) / (4096 * 25e9));
  near('turn: a 1,000-token turn stages the same rows for fewer tokens', C.turnCeiling(m, card, { ...args, kvV: 'f16', newTokens: 1000, outTokens: 1024, formatKey: 'bf16', sparseKv: host }).prefillCopySeconds, (12 * kvPos * (131572 - 32768)) / (1000 * 25e9));
  same('turn: and the misses a decode step waits on', turn.decodeLinkSeconds > 0, true);

  // A GPU that uses host memory has nothing to move.
  const unified = unit(800, { memoryGB: 512 });
  const u = C.fit(m, unified, { ...args, sparseKv: host });
  same('no host link: the cache stays', u.sparseKv.moved, false);
  near('no host link: GPU memory as before', u.kv, C.fit(m, unified, args).kv);
  same('no host link: decode as before', C.decodeCeiling(m, unified, { ...args, sparseKv: host }).hostKv, null);
  // A model with no block-sparse layers is untouched.
  const dense = MODELS.qwen38_27b;
  same('no sparse layers: no record', C.fit(dense, card, { ...args, sparseKv: host }).sparseKv, null);
  near('no sparse layers: same cache', C.fit(dense, card, { ...args, sparseKv: host }).kv, C.fit(dense, card, args).kv);

  // GLM-5.3-Flash: 11 sparse layers of MLA, a 512-value latent (1,024 B at
  // F16) and 17 B of index key a position. Tensor parallel copies the latent
  // and the index keys to every card, so each card fetches every miss over
  // its own link and stages every row.
  const glm = MODELS.glm53_flash;
  const g4 = { bpw: 4, depth: 131072, kvK: 'f16', cards: 4, mode: 'tensor' };
  near('GLM TP4: four copies of 32K latents and of every index key', C.fit(glm, card, { ...g4, sparseKv: host }).kv, 11 * 4 * (1024 * 32768 + 17 * 131072));
  near('GLM TP4: each card fetches all of its misses', C.decodeCeiling(glm, card, { ...g4, sparseKv: host }).hostKv.seconds, (miss * 11 * 1024 * 2048) / 25e9);
  near('GLM TP4: four copies staged over four links', C.prefillCeiling(glm, card, { cards: 4, mode: 'tensor', formatKey: 'bf16', depth: 131072, sparseKv: host, kvK: 'f16' }).hostKv.cap, (4096 * 4 * 25e9) / (4 * 11 * 1024 * (131072 - 32768)));
}

// A line with no named model but a stated size gets a weights-only bound.
{
  const line = { model: null, modelParams: { total: 27e9 }, rig: { units: [{ unit: 'x', count: 1 }] }, quant: { format: 'Q8_0', key: 'q8_0' } };
  const c = C.ceilingFor(line, { metric: 'decode', depth: null, streams: 1, basis: 'per-stream' }, { x: unit(256) });
  near('a 27B dense model at Q8_0 on 256 GB/s', c.tps, 256e9 / ((27e9 * 8.5) / 8));
}

// check-ceilings must fail on a reading above its ceiling.
{
  const doc = JSON.parse(fs.readFileSync(path.join(root, 'data/compendium.json'), 'utf8'));
  const l = doc.lines.find(x => x.id === 'x_5090_qwen3_32b_llamacpp');
  l.results.find(r => r.metric === 'decode' && r.depth === 32768).value = 900;
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'ceilings-')), 'bad.json');
  fs.writeFileSync(file, JSON.stringify(doc));
  const run = spawnSync('node', [path.join(root, 'tools/check-ceilings.mjs'), file], { encoding: 'utf8' });
  const ok = run.status === 1 && /x_5090_qwen3_32b_llamacpp decode@32768/.test(run.stderr);
  if (!ok) failed++;
  console.log(`${ok ? '✓' : '✗'} check-ceilings fails on an impossible reading${ok ? '' : ` -- exit ${run.status}: ${run.stderr.slice(0, 200)}`}`);
}

// A first token sooner than the new tokens could be prefilled is as impossible:
// 19 tokens on a 3090 at 155K take at least about a millisecond.
{
  const doc = JSON.parse(fs.readFileSync(path.join(root, 'data/compendium.json'), 'utf8'));
  const l = doc.lines.find(x => x.id === 'l_3090_ink2mini_udq4kxl_fork');
  l.results.find(r => r.metric === 'ttft' && r.cache === 'hit').value = 0.0001;
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'ceilings-')), 'ttft.json');
  fs.writeFileSync(file, JSON.stringify(doc));
  const run = spawnSync('node', [path.join(root, 'tools/check-ceilings.mjs'), file], { encoding: 'utf8' });
  const ok = run.status === 1 && /l_3090_ink2mini_udq4kxl_fork ttft@155000: 0.0001 is \d+% of a [\d.]+ s floor/.test(run.stderr);
  if (!ok) failed++;
  console.log(`${ok ? '✓' : '✗'} check-ceilings fails on a first token faster than its floor${ok ? '' : ` -- exit ${run.status}: ${run.stderr.slice(0, 200)}`}`);
}

// ...but not on one whose line offloaded that metric beyond what the ceiling
// counts, and only for the metric named.
{
  const doc = JSON.parse(fs.readFileSync(path.join(root, 'data/compendium.json'), 'utf8'));
  const l = doc.lines.find(x => x.id === 'x_5090_qwen3_32b_llamacpp');
  const pre = l.results.find(r => r.metric === 'prefill');
  pre.value *= 10;
  l.offload = { to: 'CPU', metrics: ['prefill'], note: 'test' };
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'ceilings-')), 'offload.json');
  fs.writeFileSync(file, JSON.stringify(doc));
  const pass = spawnSync('node', [path.join(root, 'tools/check-ceilings.mjs'), file], { encoding: 'utf8' }).status === 0;
  l.offload.metrics = ['decode'];
  fs.writeFileSync(file, JSON.stringify(doc));
  const fail = spawnSync('node', [path.join(root, 'tools/check-ceilings.mjs'), file], { encoding: 'utf8' }).status === 1;
  const ok = pass && fail;
  if (!ok) failed++;
  console.log(`${ok ? '✓' : '✗'} an offloaded metric is exempt, and only that metric${ok ? '' : ` -- prefill offload passed: ${pass}, decode offload failed it: ${fail}`}`);
}

// A module is priced with the cheapest one-module board for its socket that it
// is not reported to fail in; systems and multi-slot boards never count, and a
// module whose socket has no priced board stays at its own price, flagged.
{
  const { normalize } = await import('../assets/data.js');
  const { borrowedShares } = await import('../assets/tables.js');
  const mod = (id, socket, usd) => ({ id, label: id, arch: 'g', formFactor: { name: socket, source: 't' }, pricing: { street: { usd, asOf: '2026' } } });
  const board = (id, socket, usd, extra = {}) => ({ id, label: id, socket, slots: 1, fits: [], sources: [], pricing: { usd, asOf: '2026', includes: 't' }, ...extra });
  const d = normalize({
    units: [mod('m2', 'SXM2', 100), mod('m2x', 'SXM2', 100), mod('m5', 'SXM5', 1000), { id: 'pc', label: 'pc', arch: 'g', formFactor: { name: 'PCIe', source: 't' }, pricing: { street: { usd: 500, asOf: '2026' } } }],
    carriers: [
      board('cheap', 'SXM2', 60, { fits: [{ unit: 'm2x', status: 'fails', peer: 'pcie' }] }),
      board('dear', 'SXM2', 90, { fits: [{ unit: 'm2', status: 'verified', peer: 'pcie' }] }),
      board('quad', 'SXM2', 10, { slots: 4 }),
      board('server', 'SXM2', 5, { kind: 'system' }),
    ],
  });
  const u = Object.fromEntries(d.UNITS.map(x => [x.id, x]));
  same('an SXM2 module takes the cheapest one-module board', u.m2.adapter.id, 'cheap');
  same('... and its price is added', u.m2.priceEach, 160);
  same('... with its fit status on that board (none listed)', u.m2.adapter.status, null);
  same('a module reported to fail on the cheapest board takes the next', u.m2x.adapter.id, 'dear');
  same('... at its price', u.m2x.priceEach, 190);
  same('an SXM5 module with no priced board stays at its own price', u.m5.priceEach, 1000);
  same('... and says no adapter is priced', u.m5.adapter.usd, null);
  same('a PCIe card takes no adapter', u.pc.adapter, null);
  same('... and keeps its street price', u.pc.priceEach, 500);
  same('own shares are not borrowed', borrowedShares({ decode: { level: 'model' }, prefill: { level: 'arch' } }), false);
  same('a ledger prefill share is borrowed', borrowedShares({ decode: { level: 'chip' }, prefill: { level: 'ledger' } }), true);
  same('a one-card ledger decode share is borrowed', borrowedShares({ decode: { level: 'ledger-single' }, prefill: { level: 'unit' } }), true);
}

if (failed) {
  console.error(`\n✗ ${failed} ceiling check${failed > 1 ? 's' : ''} failed`);
  process.exit(1);
}
console.log('\n✓ ceilings agree with the hand arithmetic');
