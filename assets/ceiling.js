// What the hardware allows for one model, before any software is involved.
//
// Every function here is a pure function of catalog facts (a unit's bandwidth,
// capacity and rated throughput) and model-shape facts (assets/models.js, read
// from each model's published config.json). Nothing here reads a benchmark.
// Observations are compared against these numbers; they never feed them.
//
// The two ceilings are not equally useful, and the page says so:
//
//   Decode (one stream, one token per pass) is bound by memory bandwidth. Each
//   step must read every active weight once, the whole KV cache of every
//   full-attention layer, the window of every sliding-window layer, and the
//   recurrent state of every linear-attention layer. That makes it a tight,
//   honest upper bound, and the one that moves with context depth.
//
//   Prefill is bound by rated matrix throughput at the precision the engine
//   actually multiplies in. Real prefill sits far below it -- attention
//   kernels, MoE routing, small expert GEMMs and batch scheduling all cost --
//   so it bounds what is possible without predicting what is likely.
//
// Both stay upper bounds by leaning generous wherever a choice exists: perfect
// overlap, perfect multi-card scaling, no kernel-launch or synchronization
// cost, and only the bytes a step cannot avoid reading.

import { MODELS, DRAFTERS } from './models.js';
import { PRECISION_MAP, ARCH_TO_DEQUANT_FAMILY } from './dequant-map.js';

/** Bytes per cached element, for every KV cache type a line on this page uses. */
export const KV_BYTES_PER_ELEMENT = {
  f32: 4,
  f16: 2,
  bf16: 2,
  fp8: 1,
  // Strata's and Basalt's --kv int8: a byte a value; the per-row scales are not counted.
  int8: 1,
  // Basalt's --kv nvfp4: E2M1 codes and an E4M3 scale per 16 values.
  nvfp4: 9 / 16,
  q8_0: 34 / 32,
  q5_1: 24 / 32,
  q5_0: 22 / 32,
  q4_1: 20 / 32,
  q4_0: 18 / 32,
  // ExLlamaV3 cache_mode "k,v" is a bit width per tensor; nominal, scales not counted.
  '8bit': 1,
  '5bit': 5 / 8,
  '4bit': 4 / 8,
};

/** KV formats the calculator offers. */
export const KV_CHOICES = [
  { id: 'f16', label: 'F16 / BF16' },
  { id: 'q8_0', label: 'Q8_0' },
  { id: 'q4_0', label: 'Q4_0' },
];

/**
 * Weight formats: storage width (bits per weight, scales included) and the
 * family that decides which matrix precision an engine multiplies in.
 *
 * Block types are exact (from the struct layouts in ggml-common.h). Named GGUF
 * recipes (Q4_K_M ...) mix block types per tensor role, so their width is a
 * typical average and depends on the model -- confidence 'e'. A line that
 * records its own measured bpw always wins over these.
 *
 *   q4_k / q5_k / q6_k / q8_0 / mxfp4 / nvfp4: ggml-common.h block sizes
 *   mlx 4-bit: 4-bit codes + an fp16 scale and bias per 64-weight group
 */
export const WEIGHT_FORMATS = {
  q4_k_m: { label: 'Q4_K_M', bpw: 4.83, confidence: 'e', family: 'kquant', note: 'GGUF recipe: Q4_K with Q6_K for some tensors; a typical average' },
  q4_k_xl: { label: 'UD-Q4_K_XL', bpw: null, confidence: 'i', family: 'kquant', note: 'Unsloth dynamic recipe; width varies by model and is not recorded here' },
  q5_k_m: { label: 'Q5_K_M', bpw: 5.69, confidence: 'e', family: 'kquant', note: 'GGUF recipe; a typical average' },
  q6_k: { label: 'Q6_K', bpw: 6.5625, confidence: 'm', family: 'kquant', note: 'ggml block_q6_K: (2+16+192) B per 256 weights' },
  q8_0: { label: 'Q8_0', bpw: 8.5, confidence: 'm', family: 'legacy8bit', note: 'ggml block_q8_0: 34 B per 32 weights' },
  // The dispatch research groups the legacy quants with Q8_0 ("Legacy/K-quants
  // ... execute at INT8"), so Q4_0 shares its family.
  q4_0: { label: 'Q4_0', bpw: 4.5, confidence: 'm', family: 'legacy8bit', note: 'ggml block_q4_0: 18 B per 32 weights' },
  q3_k_m: { label: 'Q3_K_M', bpw: 3.91, confidence: 'e', family: 'kquant', note: 'GGUF recipe; a typical average' },
  iq: { label: 'IQ-series', bpw: null, confidence: 'i', family: 'iq', note: 'width depends on the IQ type and recipe' },
  mxfp4: { label: 'MXFP4', bpw: 4.25, confidence: 'm', family: 'mxfp4', note: 'ggml block_mxfp4: 17 B per 32 weights' },
  nvfp4: { label: 'NVFP4', bpw: 4.5, confidence: 'm', family: 'nvfp4', note: 'ggml block_nvfp4: 36 B per 64 weights' },
  mlx4: { label: 'MLX 4-bit', bpw: 4.5, confidence: 'e', family: 'mlx', note: 'MLX default: group size 64 with an fp16 scale and bias per group' },
  // GPTQ, AWQ and AutoRound INT4 checkpoints served by vLLM-style engines:
  // weight-only, dequantized and multiplied in 16-bit, so the bf16 family's
  // precision rule applies. Group size and which layers stay 16-bit vary, so
  // the line records its own width or bytes per step.
  w4a16: { label: 'W4A16 (INT4 weights, 16-bit math)', bpw: null, confidence: 'i', family: 'bf16', note: 'GPTQ / AWQ / AutoRound INT4, weight-only; width varies with group size and with what stays 16-bit' },
  exl3: { label: 'EXL3', bpw: null, confidence: 'i', family: 'exl3', note: 'ExLlamaV3 trellis quant; the line records its own bpw' },
  fp8: { label: 'FP8 checkpoint', bpw: 8, confidence: 'm', family: 'fp8', note: 'one byte per weight, as served from safetensors by vLLM and similar' },
  bf16: { label: 'BF16 / FP16', bpw: 16, confidence: 'm', family: 'bf16', note: 'unquantized' },
};

/** Weight formats the calculator offers, in the order shown. */
export const WEIGHT_CHOICES = ['q4_k_m', 'q8_0', 'mxfp4', 'nvfp4', 'fp8', 'bf16'];

export const DEPTH_CHOICES = [4096, 32768, 131072, 262144];

/**
 * A turn: the tokens a message adds to a cached conversation, and the tokens
 * the model writes back. A coding session reaches hundreds of thousands of
 * tokens a few thousand at a time, so these, not a cold prompt, are what a
 * single user waits on.
 */
export const TURN_IN_CHOICES = [1024, 4096, 16384, 65536];
export const TURN_OUT_CHOICES = [512, 1536, 4096, 16384];

/**
 * Speculative-decoding weights the fit check can count: none, the model's own
 * MTP head, or a separate drafter recorded for it. Either sits in GPU memory
 * at the weights' bits per weight; a drafter brings its own cache too.
 */
export const SPEC_CHOICES = [
  { id: 'off', label: 'None', title: 'Count no draft weights' },
  { id: 'mtp', label: 'MTP head', title: "Count the model's multi-token-prediction head, which has to be resident when speculative decoding uses it" },
  { id: 'drafter', label: 'Drafter', title: 'Count a separate draft model recorded for this model (DFlash2 ...), with its own cache' },
];

/**
 * The draft weights a model would hold under a speculative setting, or why it
 * has none. { kind, label, params, shape? } or { missing }; null when off.
 */
export function draftFor(modelId, spec) {
  if (!spec || spec === 'off') return null;
  const m = MODELS[modelId];
  if (!m) return { missing: 'model shape not recorded' };
  if (spec === 'mtp') {
    if (m.params.mtp == null) return { missing: 'MTP head not counted for this model' };
    if (!m.params.mtp) return { missing: 'no MTP head in the checkpoint' };
    return { kind: 'mtp', label: 'MTP head', params: m.params.mtp };
  }
  const d = Object.values(DRAFTERS).find(x => x.for === modelId);
  if (!d) return { missing: 'no drafter recorded' };
  return { kind: 'drafter', label: d.label, params: d.params.total, shape: d };
}

/** Bytes of a model's lookup tables (n-gram / Engram) as shipped, or at `bits` when that is fewer. */
export const lookupBytes = (m, bits = null) => {
  if (!m?.params?.lookup) return 0;
  const shipped = m.params.lookupBits ?? 16;
  return (m.params.lookup * (bits != null && bits < shipped ? bits : shipped)) / 8;
};

// --- Lookup tables ------------------------------------------------------------
//
// An n-gram or Engram table is read a few rows per token, at addresses that
// depend on the token ids alone, so a token's rows can be requested the moment
// it is sampled and only have to arrive by the layer that reads them. From
// host RAM that costs nothing a ceiling can see: kilobytes per token, fetched
// while the first layers run. From an SSD the rows are small random reads; the
// time they take beyond that window is added to every token.

export const TABLE_PLACES = [
  { id: 'ram', label: 'Host RAM', title: 'Rows are prefetched from host memory while the first layers run: no cost to decode or prefill. The host must hold the tables' },
  { id: 'ssd', label: 'SSD', title: 'Rows are read from the drive chosen below; read time beyond the layers before the table is added to each token, and the drive caps prefill' },
  { id: 'gpu', label: 'GPU memory', title: 'The tables count toward GPU memory, as SGLang places DeepSeek V4.1 Engram by default' },
];

/** Table precision: as shipped, or the quantized copies that exist (FP8; IQ4_NL at 4.5 bits). */
export const TABLE_BITS = [
  { id: 'shipped', label: 'As shipped', bits: null, title: 'The precision the checkpoint ships the tables in' },
  { id: '8', label: '8-bit', bits: 8, title: 'As in FP8 copies (RadixArk NVFP4 checkpoints carry an FP8 n-gram table)' },
  { id: '4.5', label: '4.5-bit', bits: 4.5, title: 'As in IQ4_NL copies (the 28.8 GB Flash-Next table Strata reads)' },
];

/** Host memory sizes to check the tables against, GB (read as GiB, as DIMMs are). null: not chosen. */
export const HOST_RAM_CHOICES = [null, 32, 64, 128, 256, 512, 1024, 1536];

/** Host memory the OS and the engine process keep for themselves. A round assumption, not a measurement. */
export const HOST_RESERVE_BYTES = 8 * 2 ** 30;

/** A drive's queue-depth-1 read time in seconds, from a stated latency or its QD1 IOPS. */
export const driveLatency = d => (d?.randomRead?.latencyUs != null ? d.randomRead.latencyUs / 1e6 : d?.randomRead?.qd1Iops ? 1 / d.randomRead.qd1Iops : null);

/**
 * Seconds to read `rows` small random rows from a drive, each one read: all
 * requested together (one latency, then the drive's peak rate), or one after
 * another (a latency each, as page faults on one thread would be).
 */
export function driveReadSeconds(rows, d, pattern = 'together') {
  const lat = driveLatency(d);
  const iops = d?.randomRead?.peakIops;
  if (lat == null || (pattern === 'together' && !iops)) return null;
  return pattern === 'together' ? lat + rows / iops : rows * lat;
}

/** Lookup rows a token reads, over all of a model's tables; null when not recorded. */
export const lookupRowsPerToken = m => (m?.lookupReads ? m.lookupReads.tables.reduce((n, t) => n + t.rows, 0) : null);

/**
 * Seconds a decode step stalls on rows read from a drive. Every table's rows
 * are requested when the step starts; each table's rows must land by the time
 * the layers before it have run (step time spread evenly over the layers).
 */
export function lookupStallSeconds(m, d, stepSeconds, { streams = 1, pattern = 'together' } = {}) {
  if (!m?.lookupReads || !m.layers) return null;
  let rows = 0;
  let stall = 0;
  for (const t of m.lookupReads.tables) {
    rows += t.rows * streams;
    const read = driveReadSeconds(rows, d, pattern);
    if (read == null) return null;
    stall = Math.max(stall, read - (stepSeconds * (t.layer - 1)) / m.layers);
  }
  return stall;
}

/**
 * Where a model's lookup tables sit and what that costs, under the settings:
 * { bytes, place, gpu (bytes added to GPU memory), host {need, have, holds}, drive }.
 * null when the model has no tables.
 */
export function tablePlan(m, { place = 'ram', bits = null, hostGB = null, drive = null } = {}) {
  const bytes = lookupBytes(m, bits);
  if (!bytes) return null;
  const shipped = m.params.lookupBits ?? 16;
  const plan = { bytes, bits: bits != null && bits < shipped ? bits : shipped, shipped, place, gpu: place === 'gpu' ? bytes : 0, rows: lookupRowsPerToken(m) };
  if (place === 'ram') {
    const have = hostGB != null ? hostGB * 2 ** 30 - HOST_RESERVE_BYTES : null;
    plan.host = { need: bytes, have, holds: have == null ? null : bytes <= have };
  }
  if (place === 'ssd') plan.drive = drive;
  return plan;
}

// --- Routed experts in host RAM -------------------------------------------------
//
// An MoE model's routed experts are most of its weights but a small share of
// what a token reads, so engines can leave them in host RAM for the CPU to
// compute (llama.cpp's --cpu-moe and --n-cpu-moe, ik_llama.cpp,
// KTransformers). A token then runs layer by layer: the GPU does attention, the
// router and any shared expert, and the CPU reads the routed experts the token
// picked at the host's memory bandwidth. The two take turns, so their times add.

export const EXPERT_PLACES = [
  { id: 'gpu', label: 'GPU memory', title: 'Every weight in GPU memory' },
  {
    id: 'overflow',
    label: 'Overflow to CPU',
    title: "As many layers' routed experts as fit stay in GPU memory; the rest sit in host RAM and the CPU computes them at the host's memory bandwidth, as llama.cpp's --n-cpu-moe does when tuned to the GPUs",
  },
  {
    id: 'cpu',
    label: 'All on CPU',
    title: "Every layer's routed experts in host RAM, computed by the CPU, as llama.cpp's --cpu-moe does; GPU memory holds attention, any shared expert and the cache",
  },
];

/** Whether a model records the routed-expert weights that can move to host RAM. */
export const hasRoutedExperts = m => !!(m?.moe?.routed && m.moe.layers && m.moe.experts && m.moe.expertsPerToken);

/** The expert setting when it moves weights for this model, else null. */
const movedExperts = (m, experts) => (experts && experts.place && experts.place !== 'gpu' && hasRoutedExperts(m) ? experts : null);

/**
 * Times a token reads each MoE layer's routed experts, on average. A looped
 * span's layers are read once per pass. Which layers an engine moves to host
 * RAM is not modelled, so the extra passes are spread evenly over all of them.
 */
export const routedPasses = m => (m.loop ? (m.moe.layers + (m.loop.passes - 1) * m.loop.moeLayers) / m.moe.layers : 1);

/** Routed-expert weights one token reads from `layers` of a model's MoE layers. */
export const routedReadParams = (m, layers = m.moe.layers) => m.moe.routed * (m.moe.expertsPerToken / m.moe.experts) * (layers / m.moe.layers) * routedPasses(m);

/**
 * Per-card working memory an engine needs beyond weights and cache (runtime
 * context, activations, workspaces). Real engines vary from well under this to
 * several times it; one GiB keeps "fits" from being declared on a card filled
 * to the last byte without pretending to model any particular engine.
 */
export const RESERVE_BYTES_PER_CARD = 2 ** 30;

const GiB = 2 ** 30;

// --- Model shape ------------------------------------------------------------

export const modelById = id => MODELS[id] ?? null;

/**
 * Layers a token passes through, by type. A looped model (Inkling 2 Mini)
 * runs a span of its layers several times with the same weights. Each pass
 * keeps its own keys, values and convolution state, so the cache and the
 * attention work count every pass. The weights are stored once.
 */
export function appliedLayerTypes(m) {
  if (!m.loop) return m.layerTypes;
  const out = { ...m.layerTypes };
  for (const [type, n] of Object.entries(m.loop.layerTypes)) out[type] = (out[type] ?? 0) + (m.loop.passes - 1) * n;
  return out;
}

/** full | sliding | linear -- what decides how a model's decode cost grows with depth. */
export function attentionLayout(m) {
  const t = m.layerTypes;
  if (t.linear_attention) return 'linear';
  if (t.sliding_attention) return 'sliding';
  return 'full';
}

export const LAYOUT_LABEL = {
  full: 'Full attention on every layer',
  sliding: 'Sliding-window + full attention',
  linear: 'Linear (recurrent) + full attention',
};

/**
 * Attention shape of one layer type. Most models use one shape everywhere;
 * Gemma 4 gives its full-attention layers fewer, wider KV heads than its
 * sliding layers, and shares one projection for keys and values there.
 */
function attnShape(m, type) {
  const o = m.attention?.[type] ?? {};
  return {
    heads: o.heads ?? m.heads,
    kvHeads: o.kvHeads ?? m.kvHeads,
    headDim: o.headDim ?? m.headDim,
    tensors: o.keysEqualValues ? 1 : 2,
  };
}

/**
 * Cached elements per position on one layer of a type, split into the K and V
 * parts so each can carry its own cache format. MLA (GLM-4.7-Flash) caches one
 * compressed latent plus a rotary key per position, shared by every head.
 */
function kvElements(m, type) {
  if (m.mla && type === 'full') return { k: m.mla.kvLoraRank + m.mla.ropeDim, v: 0 };
  const s = attnShape(m, type);
  return { k: s.kvHeads * s.headDim, v: s.tensors === 2 ? s.kvHeads * s.headDim : 0 };
}

function kvBytesPerPosition(m, type, k, v) {
  const bk = KV_BYTES_PER_ELEMENT[k];
  const bv = KV_BYTES_PER_ELEMENT[v];
  if (bk == null || bv == null) return null;
  const e = kvElements(m, type);
  return e.k * bk + e.v * bv;
}

/** Bytes per index-key value in the narrowest form an engine here keeps them: 1Cat-vLLM's V4.1 build, FP4 with scales, 68 B a 128-value key. */
const INDEX_KEY_BYTES = 68 / 128;

/**
 * Bytes a block-sparse layer's indexer caches per position: one key per key
 * head for each pool of positions. Every step scans all of them to choose what
 * to read, so they cost cache and bandwidth at every depth. Engines keep them
 * at different widths; the bound takes the narrower of the cache's key width
 * and 1Cat-vLLM's FP4 rows. 0 for a layer with no indexer.
 */
function indexBytesPerPosition(m, k) {
  const ix = m.sparse?.index;
  const b = KV_BYTES_PER_ELEMENT[k];
  if (!ix || b == null) return 0;
  return (ix.keyHeads * ix.headDim * Math.min(b, INDEX_KEY_BYTES)) / ix.pool;
}

/**
 * Positions one layer of a type attends over at a depth. A sliding layer sees
 * at most its window. A block-sparse layer (Qwen3.8-Flash-Next's "full"
 * layers) selects at most its budget of positions, though it still stores
 * all of them.
 */
function attended(m, type, depth) {
  if (type === 'sliding') return Math.min(depth, m.slidingWindow ?? depth);
  return Math.min(depth, m.sparse?.budget ?? depth);
}

/** KV bytes held for one sequence at a depth, indexer keys included -- what has to fit. null for an unknown cache type. */
export function kvBytesAt(m, depth, k = 'f16', v = k) {
  const full = kvBytesPerPosition(m, 'full', k, v);
  const slide = kvBytesPerPosition(m, 'sliding', k, v);
  if (full == null) return null;
  const t = appliedLayerTypes(m);
  return (t.full_attention ?? 0) * (full + indexBytesPerPosition(m, k)) * depth + (t.sliding_attention ?? 0) * slide * Math.min(depth, m.slidingWindow ?? depth);
}

/**
 * KV bytes one decode step has to read at a depth -- what bandwidth pays for.
 * A block-sparse layer reads the positions it selects and its indexer's keys
 * for every position.
 */
export function kvReadBytesAt(m, depth, k = 'f16', v = k) {
  const full = kvBytesPerPosition(m, 'full', k, v);
  const slide = kvBytesPerPosition(m, 'sliding', k, v);
  if (full == null) return null;
  const t = appliedLayerTypes(m);
  return (t.full_attention ?? 0) * (full * attended(m, 'full', depth) + indexBytesPerPosition(m, k) * depth) + (t.sliding_attention ?? 0) * slide * attended(m, 'sliding', depth);
}

/** KV bytes per token of context on the full-attention layers, indexer keys included -- the slope of the cache. */
export function kvBytesPerToken(m, k = 'f16', v = k) {
  const full = kvBytesPerPosition(m, 'full', k, v);
  return full == null ? null : (appliedLayerTypes(m).full_attention ?? 0) * (full + indexBytesPerPosition(m, k));
}

/**
 * Copies of a layer type's cache across the cards. Under tensor parallel each
 * card holds the heads it computes, so a type with fewer KV heads than cards is
 * copied onto the rest; MLA's compressed cache is one latent shared by every
 * head, so every card holds all of it.
 */
function kvCopies(m, type, cards, mode) {
  if (mode !== 'tensor') return 1;
  if (type === 'full' && m.mla) return cards;
  return Math.max(1, cards / attnShape(m, type).kvHeads);
}

// --- Sparse layers' cache in host RAM -------------------------------------------
//
// A block-sparse layer reads only the positions its indexer selects, so its
// keys and values can sit in pinned host RAM with a bounded set of positions
// kept in GPU memory: Strata streams Flash-Next's this way (--kv-resident,
// 32,768 cells a layer), and 1Cat-vLLM's DeepSeek V4.1 build keeps a 32K-position
// ring on each GPU over one host copy. The host holds every position; GPU
// memory holds the cached positions and the indexer's keys, which every step
// scans. A selected position outside the cache crosses the host link before
// the layer can attend: the selection is known only once that layer's indexer
// has run, so the copy is not hidden behind other work. A machine whose GPU
// already uses host memory (no host link) has nothing to move.

export const SPARSE_KV_PLACES = [
  { id: 'gpu', label: 'GPU memory', title: "Every position of a block-sparse layer's keys and values in GPU memory" },
  {
    id: 'host',
    label: 'Host RAM + GPU cache',
    title: "A block-sparse layer's keys and values in pinned host RAM, with 32,768 positions a layer and the indexer's keys in GPU memory, as Strata's --kv-resident and 1Cat-vLLM's DeepSeek V4.1 build do. Positions a step selects outside the cache cross the host link",
  },
];

/** Positions of each block-sparse layer kept in GPU memory: Strata's --kv-resident in the run below, and 1Cat-vLLM's V4.1 hot ring. */
export const SPARSE_RESIDENT = 32768;

/**
 * A community Strata run of Flash-Next (IQ3_S, INT8 cache, 32,768 resident
 * cells, MTP drafting up to 4 tokens a round, fresh prompts, 400 tokens
 * written, one RTX 2080 Ti) logged, per depth, the share of KV block reads
 * that hit VRAM and the MiB read from host RAM: [depth, hit share, MiB].
 *
 * Those misses include filling the pool, which starts empty: at 4K the run
 * read 54 MiB, every one of its 4,496 positions once (12 layers x 1,055 B, the
 * size its 3.09 GiB host copy of 262,144 positions gives). A pool of 32,768
 * positions fills with at most `poolMiB` of reads, and an engine that warms it
 * from prefill (MFlashKV does) or keeps the newest rows there (1Cat-vLLM's ring)
 * avoids much of that, so the ceiling counts only the misses no warm-up could
 * have avoided: the measured misses less one full pool, (1 - hit) x (1 - pool
 * / MiB read). That is 0 up to 32K, 1.52% at 128,000 and 2.99% at 250,000.
 */
export const SPARSE_HITS = {
  measured: [
    [4096, 0.9959, 54],
    [32768, 0.9771, 301.5],
    [128000, 0.9562, 606],
    [250000, 0.9425, 825],
  ],
  poolMiB: (3.09 * 1024 * 32768) / 262144,
  source: 'https://github.com/Niko1221/Strata/blob/03bb4f48bad58361bd44a3a5b360fa20ab0de6a8/docs/bench-results/2026-10-02-community-rtx2080ti-11gb/README.md',
  quote: 'strata serve: KV streaming: 94.25% of 3561648 block reads hit VRAM, 824.9 MiB read from RAM',
};

/** Misses at each measured depth that one fill of the pool cannot account for. */
const steadyMisses = SPARSE_HITS.measured.map(([d, hit, mib]) => [d, (1 - hit) * Math.max(0, 1 - SPARSE_HITS.poolMiB / mib)]);

/**
 * Share of a step's selected positions found in GPU memory at a depth: all of
 * them up to the cache's size, then 1 - the steady misses above, interpolated
 * on a log scale and held past the last depth measured, which nothing measured
 * supports.
 */
export function sparseHitRate(depth) {
  if (depth <= SPARSE_RESIDENT) return 1;
  const pts = [[SPARSE_RESIDENT, 0], ...steadyMisses.filter(([d]) => d > SPARSE_RESIDENT)];
  for (let i = 1; i < pts.length; i++) {
    const [d0, m0] = pts[i - 1];
    const [d1, m1] = pts[i];
    if (depth <= d1) return 1 - (m0 + ((m1 - m0) * Math.log(depth / d0)) / Math.log(d1 / d0));
  }
  return 1 - pts[pts.length - 1][1];
}

/** Whether a model has block-sparse layers whose cache the setting can move. */
export const hasSparseLayers = m => !!(m?.sparse && appliedLayerTypes(m).full_attention);

/** The sparse-layer setting when it moves this model's cache on this unit, else null. */
const hostKv = (m, sparseKv, unit) => (sparseKv?.place === 'host' && hasSparseLayers(m) && unit?.hostGBs ? sparseKv : null);

/**
 * What a decode step waits on the host link for: the selected positions not in
 * GPU memory (1 - the hit share of a step's selection; all of them for
 * `allMissSeconds`). Each card fetches the heads it holds over its own link,
 * so under tensor parallel the bytes split across the links (times any
 * copies); under a layer split one card at a time fetches its layers'. Link
 * latency and the work of finding the misses are left out.
 */
export function sparseMissSeconds(m, unit, { cards = 1, mode = 'single', depth, kvK = 'f16', kvV = kvK, streams = 1 }) {
  const link = unit?.hostGBs;
  const per = kvBytesPerPosition(m, 'full', kvK, kvV);
  // Up to the cache's size every position stays in GPU memory.
  if (!link || per == null || depth <= SPARSE_RESIDENT) return null;
  const selected = (appliedLayerTypes(m).full_attention ?? 0) * per * Math.min(depth, m.sparse.budget) * streams;
  const share = mode === 'tensor' ? kvCopies(m, 'full', cards, mode) / cards : 1;
  const hit = sparseHitRate(depth);
  const all = (selected * share) / (link * 1e9);
  return { hit, bytes: (1 - hit) * selected, seconds: (1 - hit) * all, allMissSeconds: all, linkGBs: link };
}

/**
 * Bytes of the sparse layers' cache that one prompt batch copies to the GPU,
 * per sequence: every row outside the cached positions, once a layer, as 1Cat-vLLM's
 * V4.1 build stages them for each chunk. An engine that copies only the rows a
 * batch selects moves less. For a cold prompt, the mean over its batches.
 */
function stagedBytes(m, depth, { cold = false, kvK = 'f16', kvV = kvK } = {}) {
  const per = kvBytesPerPosition(m, 'full', kvK, kvV) ?? 0;
  const R = SPARSE_RESIDENT;
  const rows = cold ? (depth > R ? (depth - R) ** 2 / (2 * depth) : 0) : Math.max(0, depth - R);
  return (appliedLayerTypes(m).full_attention ?? 0) * per * rows;
}

/**
 * Recurrent state per sequence across the linear-attention layers. An estimate:
 * one [keyHeadDim x valueHeadDim] matrix per value head per layer (for Mamba-2,
 * [state size x head size] per head), held at `bytesPerElement` (f32 by
 * default), short convolution state left out.
 */
export function recurrentStateBytes(m, bytesPerElement = 4) {
  const layers = appliedLayerTypes(m).linear_attention;
  if (!m.linear || !layers) return 0;
  const { valueHeads, keyHeadDim, valueHeadDim } = m.linear;
  return layers * valueHeads * keyHeadDim * valueHeadDim * bytesPerElement;
}

/** Bits per weight for a weight-format key, or a line's own recorded figure. */
export function bpwOf(formatKey, recordedBpw) {
  if (recordedBpw != null) return { bpw: recordedBpw, confidence: 'm', source: 'recorded on the line' };
  const f = WEIGHT_FORMATS[formatKey];
  if (f?.bpw == null) return { bpw: null, confidence: null, source: f ? f.note : 'weight format not recorded' };
  return { bpw: f.bpw, confidence: f.confidence, source: f.note };
}

/**
 * Parameters a token actually has to touch. A decode step reads one row of an
 * untied input embedding, not the table, so the table comes out; a tied one is
 * also the output head and is read in full. Taking it out even where a model
 * card's "active" count may already exclude it can only loosen the bound. A
 * looped span is read again on every pass after the first.
 */
export const readParams = m =>
  m.params.active + (m.loop ? (m.loop.passes - 1) * m.loop.active : 0) - (m.params.tiedEmbeddings ? 0 : (m.params.inputEmbedding ?? 0));

/** Most engines need the attention heads to divide evenly across tensor-parallel cards. */
export const splitsEvenly = (m, cards) => cards === 1 || m.heads % cards === 0;

// --- Decode -----------------------------------------------------------------

/**
 * Bytes one decode step must read, for `streams` sequences each `depth` deep.
 * Weights are read once per step whatever the stream count; cache and state
 * are per sequence.
 */
export function decodeBytesPerStep(m, { bpw, depth, kvK = 'f16', kvV = kvK, streams = 1, weightBytes = null }) {
  if (!m?.params?.active || (bpw == null && weightBytes == null)) return null;
  // A checkpoint that mixes widths (4-bit experts, 16-bit everything else)
  // records what a step reads, summed from its own headers; one width would
  // misstate it either way.
  const weights = weightBytes ?? (readParams(m) * bpw) / 8;
  const kv = kvReadBytesAt(m, depth, kvK, kvV);
  if (kv == null) return null;
  const state = recurrentStateBytes(m);
  return { weights, kv: kv * streams, state: state * streams, total: weights + (kv + state) * streams };
}

/** Bandwidth a decode step can draw on: every card's under tensor parallel, one card's under a layer split. */
export function decodeBandwidthGBs(unit, cards, mode) {
  if (!unit?.memoryBandwidthGBs) return null;
  return mode === 'tensor' ? unit.memoryBandwidthGBs * cards : unit.memoryBandwidthGBs;
}

/**
 * Decode ceiling in tokens/sec. Per stream unless `basis` is 'aggregate'.
 * A layer split runs one card at a time for a single sequence, so it gets one
 * card's bandwidth however many cards hold the model.
 */
export function decodeCeiling(m, unit, { cards = 1, mode = 'single', bpw, depth, kvK, kvV, streams = 1, basis = 'per-stream', table = null, experts = null, draft = null, weightBytes = null, sparseKv = null }) {
  const bytes = decodeBytesPerStep(m, { bpw, depth, kvK, kvV, streams, weightBytes });
  const bw = decodeBandwidthGBs(unit, cards, mode);
  if (!bytes || !bw) return null;
  const per = s => (basis === 'aggregate' ? streams / s : 1 / s);
  // Routed experts in host RAM: the layers the fit leaves on the CPU are read
  // there, at the host's bandwidth, after the GPU's share of the same token.
  let ex = movedExperts(m, experts);
  if (ex && ex.cpuLayers == null) ex = fit(m, unit, { cards, mode, bpw, depth, kvK, kvV, streams, draft, table, experts: ex, sparseKv })?.experts ?? null;
  let cpu = null;
  let step = bytes.total / (bw * 1e9);
  if (ex?.cpuLayers > 0) {
    const hostBW = ex.host?.bandwidthGBs ?? null;
    const cpuBytes = (routedReadParams(m, ex.cpuLayers) * bpw) / 8;
    if (!hostBW) return { tps: null, bytes, bandwidthGBs: bw, ssd: null, cpu: { unknown: 'no host memory bandwidth recorded', layers: ex.cpuLayers, of: m.moe.layers } };
    const gpuSeconds = (bytes.total - cpuBytes) / (bw * 1e9);
    const seconds = cpuBytes / (hostBW * 1e9);
    // The GPU's routed experts and shared experts can run while the CPU works on
    // the rest of the same layer (KTransformers; llama.cpp's --moe-cache-cpu-share),
    // when the GPU's share is spread over every layer. Attention and the router
    // cannot: the CPU needs their output. Taking turns, as llama.cpp does by
    // default, adds the two; the ceiling takes the overlap.
    const alongside = ((routedReadParams(m, ex.gpuLayers ?? 0) + (m.moe.sharedParams ?? 0)) * bpw) / 8 / (bw * 1e9);
    const overlapped = gpuSeconds - alongside + Math.max(alongside, seconds);
    step = overlapped;
    cpu = { layers: ex.cpuLayers, of: m.moe.layers, bytes: cpuBytes, seconds, gpuSeconds, alongside, hostGBs: hostBW, serialTps: per(gpuSeconds + seconds), gpuTps: per(bytes.total / (bw * 1e9)) };
  }
  // The sparse layers' cache in host RAM: the misses cross the host link, after
  // the layer's indexer and before its attention.
  const host = hostKv(m, sparseKv, unit) ? sparseMissSeconds(m, unit, { cards, mode, depth, kvK, kvV, streams }) : null;
  if (host) step += host.seconds;
  // Tables on an SSD: rows requested together set the ceiling; one at a time is shown beside it.
  let ssd = null;
  if (table?.place === 'ssd') {
    const together = lookupStallSeconds(m, table.drive, step, { streams, pattern: 'together' });
    const serial = lookupStallSeconds(m, table.drive, step, { streams, pattern: 'serial' });
    ssd = together == null
      ? { unknown: !m.lookupReads ? 'rows per token not recorded' : 'no read figures for this drive' }
      : {
          stall: Math.max(0, together),
          window: m.lookupReads ? (step * (m.lookupReads.tables[0].layer - 1)) / m.layers : null,
          serialStall: serial == null ? null : Math.max(0, serial),
          serialTps: serial == null ? null : per(step + Math.max(0, serial)),
          freeTps: per(step),
        };
  }
  const tps = per(step + (ssd?.stall ?? 0));
  if (cpu) cpu.serialTps = per(cpu.gpuSeconds + cpu.seconds + (host?.seconds ?? 0) + (ssd?.stall ?? 0));
  if (host) host.allMissTps = per(step - host.seconds + host.allMissSeconds + (ssd?.stall ?? 0));
  return { tps, bytes, bandwidthGBs: bw, ssd, cpu, hostKv: host };
}

// --- Prefill ----------------------------------------------------------------

/** Mean number of cached positions a prompt's tokens attend over, for a window (Infinity = full). */
function meanAttended(promptTokens, window = Infinity) {
  const P = promptTokens;
  if (P <= 0) return 0;
  if (P <= window) return P / 2;
  // Positions below the window attend to themselves so far; the rest to a full window.
  return (window * window / 2 + (P - window) * window) / P;
}

/**
 * Matrix FLOPs per token at a context: 2 per active weight, plus attention's
 * QK^T and AV (4 x heads x headDim per attended position on a softmax layer)
 * and a linear layer's state update and readout.
 *
 * `cold` gives the mean over a prompt evaluated from empty; otherwise the cost
 * of one more token appended at `depth`.
 */
export function prefillFlopsPerToken(m, depth, { cold = false } = {}) {
  if (!m?.params?.active) return null;
  const t = appliedLayerTypes(m);
  // Mean positions a token attends over: half the prompt for a cold one (within
  // a window or budget), all of them for one appended at depth.
  const span = (type, cap) => (cold ? meanAttended(depth, cap) : attended(m, type, depth));
  const per = type => 4 * attnShape(m, type).heads * attnShape(m, type).headDim;
  const softmax =
    (t.full_attention ?? 0) * per('full') * span('full', m.sparse?.budget ?? Infinity) +
    (t.sliding_attention ?? 0) * per('sliding') * span('sliding', m.slidingWindow ?? Infinity);
  const linear = m.linear && t.linear_attention
    ? 4 * t.linear_attention * m.linear.valueHeads * m.linear.keyHeadDim * m.linear.valueHeadDim
    : 0;
  // A block-sparse layer's indexer scores every cached key, one per pool of
  // positions, with each of its heads (one multiply-add per value).
  const ix = m.sparse?.index;
  const index = ix ? ((t.full_attention ?? 0) * 2 * ix.heads * ix.headDim * (cold ? meanAttended(depth) : depth)) / ix.pool : 0;
  return 2 * readParams(m) + softmax + linear + index;
}

/**
 * The matrix precision a weight format actually multiplies in on a unit.
 * GGUF families follow llama.cpp's own kernel dispatch (assets/dequant-map.js);
 * an FP8 checkpoint runs in FP8 only where the silicon has FP8 matrix units and
 * is upcast to 16-bit elsewhere; unquantized weights run in BF16 where native.
 * Anything ungrounded falls back to FP16 and says so.
 */
export function computePrecision(unit, formatKey) {
  const family = WEIGHT_FORMATS[formatKey]?.family ?? null;
  const fmt = unit.formats ?? {};
  if (family === 'fp8') {
    return fmt.fp8 === 'native'
      ? { precision: 'fp8', grounded: true, note: 'FP8 checkpoint on FP8 matrix units' }
      : { precision: 'fp16', grounded: true, note: 'no FP8 matrix units: weights upcast to 16-bit' };
  }
  if (family === 'exl3') {
    // ExLlamaV3 rebuilds EXL3 weights to FP16 for any batch over 144 rows and
    // multiplies in FP16 (modules/quant/exl3.py reconstruct_hgemm; hgemm.cu
    // takes an FP16-accumulate kernel on Ampere and later where it pays, else
    // cuBLAS with FP32 accumulation). A prompt is far over 144 rows.
    return fmt.fp16 === 'absent'
      ? { precision: 'fp16', grounded: false, note: 'ExLlamaV3 multiplies prompts in FP16, but this card has no FP16 matrix units' }
      : { precision: 'fp16', grounded: true, note: 'ExLlamaV3 rebuilds EXL3 weights to FP16 for prompt batches and multiplies in FP16' };
  }
  if (family === 'bf16') {
    // An unquantized checkpoint may be FP16 or BF16; an upper bound takes the
    // faster of the two the card's matrix units take natively.
    const v = unit.compute?.values ?? {};
    const native = ['bf16', 'fp16'].filter(p => fmt[p] === 'native' && v[p] != null);
    const best = native.sort((a, b) => v[b] - v[a])[0];
    return best
      ? { precision: best, grounded: true, note: `16-bit weights at the faster of this card's native FP16 and BF16 rates (${best.toUpperCase()})` }
      : { precision: 'fp16', grounded: false, note: 'no rated native 16-bit matrix figure: FP16 assumed' };
  }
  const dq = ARCH_TO_DEQUANT_FAMILY[unit.arch];
  const entry = family && dq ? PRECISION_MAP[family]?.[dq.family] : null;
  if (entry) {
    // The kernel finding is per generation; a card whose own support for that
    // precision is unconfirmed (B300's INT8) cannot borrow it.
    if (fmt[entry.precision] && fmt[entry.precision] !== 'native') {
      return {
        precision: 'fp16',
        grounded: false,
        note: `llama.cpp would use ${entry.precision.toUpperCase()} on ${dq.family}, but this card's ${entry.precision.toUpperCase()} support is ${fmt[entry.precision] === 'absent' ? 'absent' : 'unconfirmed'}; FP16 assumed`,
      };
    }
    return {
      precision: entry.precision,
      grounded: !dq.approximate,
      note: entry.note + (dq.approximate ? ` (${unit.arch} read as ${dq.family}: ${dq.approximate})` : ''),
    };
  }
  return {
    precision: 'fp16',
    grounded: false,
    note: `no grounded kernel finding for ${WEIGHT_FORMATS[formatKey]?.label ?? 'this format'} on ${unit.archLabel ?? unit.arch ?? 'this chip'}; FP16 assumed`,
  };
}

/**
 * Prefill ceiling in tokens/sec. Under either split the cards can work at
 * once (tensor parallel directly, a layer split by pipelining batches), so the
 * bound is every card's throughput -- generous, as an upper bound should be.
 */
/** Prompt batch sizes the expert-streaming cap is shown at: the ceiling's, and llama.cpp's default n_ubatch. */
export const EXPERT_BATCHES = [4096, 512];

export function prefillCeiling(m, unit, { cards = 1, mode = 'single', formatKey, depth, cold = false, table = null, experts = null, sparseKv = null, kvK = 'f16', kvV = kvK }) {
  const p = withHostCopies(m, unit, computePrefill(m, unit, { cards, formatKey, depth, cold }), { cards, mode, depth, cold, experts, sparseKv, kvK, kvV });
  if (table?.place !== 'ssd' || p.tps == null) return p;
  // A prompt's rows are all known up front, so reads overlap compute fully;
  // the drive still has to deliver every row, which caps the rate.
  const rows = lookupRowsPerToken(m);
  const d = table.drive;
  const lat = driveLatency(d);
  const iops = d?.randomRead?.peakIops;
  if (!rows || lat == null || !iops) return { ...p, ssd: { unknown: !rows ? 'rows per token not recorded' : 'no read figures for this drive' } };
  const cap = iops / rows;
  const serialCap = 1 / (rows * lat);
  return { ...p, tps: Math.min(p.tps, cap), ssd: { cap, serialCap, computeTps: p.tps, bound: cap < p.tps } };
}

/**
 * Prefill with routed experts in host RAM, when the engine copies them to the
 * GPU for each prompt batch and multiplies there: llama.cpp does this for
 * batches of 32 tokens or more, copying the experts the batch uses (at 512
 * tokens, nearly all of them), and KTransformers' layerwise GPU prefill loads
 * whole layers. The copies cross the host link once a batch, which caps
 * prefill at batch x link / bytes held on the host; each card copies over its
 * own link, and the copies are taken to overlap compute perfectly (llama.cpp
 * queues them on the compute stream, so it pays both). An engine that
 * computes the CPU's experts on the CPU instead (KTransformers' AMX path,
 * ik_llama.cpp below its threshold) is not bounded here: no CPU's matrix
 * throughput is recorded. `experts` is the fit's resolved placement
 * (cpuLayers and hostBytes).
 *
 * The sparse layers' cache in host RAM crosses the same links: each batch
 * stages the rows outside the GPU cache (stagedBytes), each card its own heads'.
 * With experts on the host too, both copies share the cap (`cpu`, with
 * `cache` bytes); the cache alone gets `hostKv`.
 */
function withHostCopies(m, unit, p, { cards, mode, depth, cold, experts, sparseKv, kvK, kvV }) {
  const ex = movedExperts(m, experts);
  // A looped span's experts are needed again on every pass, so they cross again.
  const expertBytes = ex?.cpuLayers && ex.hostBytes ? ex.hostBytes * routedPasses(m) : 0;
  const cacheBytes = hostKv(m, sparseKv, unit) ? stagedBytes(m, depth, { cold, kvK, kvV }) * (mode === 'tensor' ? kvCopies(m, 'full', cards, mode) : 1) : 0;
  if ((!expertBytes && !cacheBytes) || p.tps == null) return p;
  const link = unit.hostGBs ? unit.hostGBs * cards : null;
  if (!link) return { ...p, cpu: { unknown: 'no host link recorded for this card' } };
  const copied = expertBytes + cacheBytes;
  const cap = batch => (batch * link * 1e9) / copied;
  const [big, small] = EXPERT_BATCHES;
  const rec = { batch: big, cap: cap(big), small, smallCap: cap(small), computeTps: p.tps, bound: cap(big) < p.tps, seconds: copied / (link * 1e9), linkGBs: link, experts: expertBytes, cache: cacheBytes };
  return { ...p, tps: Math.min(p.tps, rec.cap), [expertBytes ? 'cpu' : 'hostKv']: rec };
}

function computePrefill(m, unit, { cards, formatKey, depth, cold }) {
  const flops = prefillFlopsPerToken(m, depth, { cold });
  let prec = computePrecision(unit, formatKey);
  let key = prec.precision;
  let ops = unit.compute?.values?.[key];
  if (ops == null) {
    const v = vectorBound(unit);
    if (v) {
      prec = { precision: v.precision, vector: true, grounded: true, note: `no matrix units: the fastest rate on the shader ALUs (${v.precision.toUpperCase()}) bounds any kernel` };
      key = `${v.precision}:vector`;
      ops = v.ops;
    }
  }
  // A ceiling resting on a figure the vendor never published says so.
  if (ops != null && unit.compute?.unofficial?.includes(key)) prec = { ...prec, unofficial: true };
  if (!flops || ops == null) return { tps: null, precision: prec, flopsPerToken: flops, opsKey: key };
  return { tps: (ops * 1e12 * cards) / flops, precision: prec, flopsPerToken: flops, opsPerSec: ops * cards, opsKey: key };
}

/**
 * A card with no matrix units at all multiplies on its shader ALUs (packed
 * FP16, dot-product INT8), so whichever path a kernel takes, the fastest of
 * those rates bounds it. A card with any matrix path, or one whose formats
 * are unknown, gets no such fallback: its matrix units may be faster.
 */
export function vectorBound(unit) {
  const fmt = Object.values(unit.formats ?? {});
  if (!fmt.length || fmt.some(s => s !== 'absent')) return null;
  const vec = Object.entries(unit.compute?.values ?? {})
    .filter(([k]) => k.endsWith(':vector'))
    .sort((a, b) => b[1] - a[1]);
  return vec.length ? { precision: vec[0][0].slice(0, -':vector'.length), ops: vec[0][1] } : null;
}

// --- Capacity ---------------------------------------------------------------

/**
 * Whether weights, cache and state fit across `cards` units, after a fixed
 * per-card reserve. Catalog memory sizes are read as GiB, which is what vendors
 * mean by "32 GB" of VRAM. Under tensor parallel a model with fewer KV heads
 * than cards has to replicate them, so the cache grows by that factor.
 */
export function fit(m, unit, { cards = 1, mode = 'single', bpw, depth, kvK = 'f16', kvV = kvK, streams = 1, draft = null, table = null, experts = null, sparseKv = null }) {
  if (!m?.params?.total || bpw == null || !unit?.memoryGB) return null;
  const weights = (m.params.total * bpw) / 8;
  // Draft weights at the same bits per weight; a drafter's own cache per stream.
  const draftWeights = draft?.params ? (draft.params * bpw) / 8 : 0;
  const draftKv = draft?.shape ? (kvBytesAt(draft.shape, depth, kvK, kvV) ?? 0) : 0;
  const full = kvBytesPerPosition(m, 'full', kvK, kvV);
  const slide = kvBytesPerPosition(m, 'sliding', kvK, kvV);
  if (full == null) return null;
  const copies = type => kvCopies(m, type, cards, mode);
  const t = appliedLayerTypes(m);
  // With the sparse layers' cache in host RAM, GPU memory holds its cached positions.
  const hk = hostKv(m, sparseKv, unit);
  const fullKv = (t.full_attention ?? 0) * full * (hk ? Math.min(depth, SPARSE_RESIDENT) : depth);
  const slideKv = (t.sliding_attention ?? 0) * slide * Math.min(depth, m.slidingWindow ?? depth);
  // Indexer keys have one key head, so tensor parallel copies them to every
  // card, as 1Cat-vLLM's DeepSeek V4.1 build does (each rank scores every position
  // with its share of the index heads, and the partial scores are summed).
  const indexKv = (t.full_attention ?? 0) * indexBytesPerPosition(m, kvK) * depth;
  const indexCopies = mode === 'tensor' ? cards : 1;
  const kv = fullKv * copies('full') + indexKv * indexCopies + slideKv * copies('sliding');
  const replicate = Math.max(copies('full'), (t.sliding_attention ? copies('sliding') : 1));
  // Lookup tables count here only when placed in GPU memory; otherwise they are
  // reported beside the GPU figure (`table`), for host RAM or the SSD.
  const plan = table ?? tablePlan(m);
  const tableGpu = plan?.gpu ?? 0;
  const have = cards * (unit.memoryGB * GiB - RESERVE_BYTES_PER_CARD);
  // Routed experts in host RAM come off the GPU side, whole layers at a time;
  // "overflow" brings back as many layers as the remaining memory holds.
  const ex = movedExperts(m, experts);
  const routedBytes = ex ? (m.moe.routed * bpw) / 8 : 0;
  const perLayer = ex ? routedBytes / m.moe.layers : 0;
  const base = weights - routedBytes + draftWeights + tableGpu + streams * (kv + recurrentStateBytes(m) + draftKv);
  const gpuLayers = ex?.place === 'overflow' ? Math.max(0, Math.min(m.moe.layers, Math.floor((have - base) / perLayer))) : 0;
  const need = base + gpuLayers * perLayer;
  let movedOut = null;
  let hostRam = null;
  if (ex) {
    const cpuLayers = m.moe.layers - gpuLayers;
    movedOut = { ...ex, gpuLayers, cpuLayers, layers: m.moe.layers, hostBytes: cpuLayers * perLayer };
  }
  // The host holds every position of the sparse layers' cache, once.
  const kvHost = hk ? streams * (t.full_attention ?? 0) * full * depth : 0;
  const sparse = sparseKv?.place === 'host' && hasSparseLayers(m)
    ? hk
      ? { moved: true, host: kvHost, cached: Math.min(depth, SPARSE_RESIDENT), gpu: streams * fullKv * copies('full') }
      : { moved: false, why: 'no host link: GPU memory is host memory, or the link is not recorded' }
    : null;
  if (ex || hk) {
    // The host holds the CPU's experts, the sparse layers' cache, and the lookup tables too when they sit in host RAM.
    const tables = plan?.place === 'ram' ? plan.bytes : 0;
    const hostGB = ex?.hostGB ?? hk?.hostGB ?? null;
    const hostHave = hostGB != null ? hostGB * GiB - HOST_RESERVE_BYTES : null;
    const experts = movedOut?.hostBytes ?? 0;
    const hostNeed = experts + kvHost + tables;
    hostRam = { experts, kv: kvHost, tables, need: hostNeed, have: hostHave, holds: hostHave == null ? null : hostNeed <= hostHave };
  }
  return { need, have, fits: need <= have, weights: weights - (ex ? (m.moe.layers - gpuLayers) * perLayer : 0), kv: kv * streams, replicate, draft: draftWeights + streams * draftKv, table: plan, host: plan && !plan.gpu ? plan.bytes : 0, experts: movedOut, sparseKv: sparse, hostRam };
}

export const CARD_STEPS = [1, 2, 4, 8];

/** The fewest cards (1, 2, 4 or 8) that hold the model at this depth, or null. */
export function cardsToFit(m, unit, args) {
  for (const n of CARD_STEPS) {
    const f = fit(m, unit, { ...args, cards: n });
    if (f == null) return null;
    if (f.fits) return n;
  }
  return null;
}

export const fmtGiB = b => (b == null ? '—' : b >= 10 * GiB ? `${Math.round(b / GiB)} GiB` : `${(b / GiB).toFixed(1)} GiB`);

// --- Observations against their ceilings ------------------------------------

/**
 * The ceiling an observed point sits under, or the reason there isn't one.
 * A reason is always given rather than a silent blank: a reader deciding how
 * far to trust a row needs to know whether "no ceiling" means "unknowable"
 * or "nobody recorded the quant".
 */
/**
 * A stand-in shape for a line whose source gave only a size ("a 27B dense
 * model"): weights only, no cache counted, which can only raise the bound.
 */
const weightsOnly = p => ({
  label: 'the model as labelled',
  params: { total: p.total, active: p.active ?? p.total },
  layerTypes: { full_attention: 0 },
  heads: 1,
  kvHeads: 1,
  headDim: 1,
});

export function ceilingFor(line, point, unitById) {
  const m = modelById(line.model) ?? (line.model == null && line.modelParams ? weightsOnly(line.modelParams) : null);
  if (!m) return { why: line.model ? `no shape recorded for ${line.model}` : line.openModel ? 'the calculator has no shape for this model' : 'the model was not recorded' };
  if (!m.params?.active) return { why: `no parameter count recorded for ${m.label}` };

  const kinds = [...new Set(line.rig.units.map(u => u.unit))];
  if (kinds.length !== 1) return { why: 'mixed cards: no single ceiling' };
  const unit = unitById[kinds[0]];
  const cards = line.rig.units.reduce((n, u) => n + u.count, 0);
  const mode = cards === 1 ? 'single' : line.parallel?.mode;
  if (!mode) return { why: `${cards} cards, but the split (tensor or layer) was not recorded` };

  const { bpw } = bpwOf(line.quant.key, line.quant.bpw);
  // Bytes a step reads, where the line records them, stand in for a single width.
  const weightBytes = line.quant.readPerToken?.bytes ?? null;
  if (bpw == null && weightBytes == null) return { why: `bits per weight not recorded for ${line.quant.format}` };

  if (point.metric === 'decode') {
    const kvK = line.kvCache?.k ?? 'f16';
    const kvV = line.kvCache?.v ?? kvK;
    const c = decodeCeiling(m, unit, { cards, mode, bpw, depth: point.depth, kvK, kvV, streams: point.streams, basis: point.basis, weightBytes });
    if (!c) return { why: 'no bandwidth or cache figure to compute from' };
    const specOn = !!line.spec && line.spec.method !== 'none' && point.spec !== 'off';
    return {
      tps: c.tps,
      bound: 'bandwidth',
      speculative: specOn,
      offload: line.offload?.metrics.includes('decode') ? line.offload.to : null,
      assumedKv: !line.kvCache && !!modelById(line.model),
      weightsOnly: !modelById(line.model),
      bytes: c.bytes,
    };
  }
  if (point.metric === 'ttft') return ttftFloor(m, unit, line, point, cards);
  if (point.metric === 'prefill') {
    const p = prefillCeiling(m, unit, { cards, formatKey: line.quant.key, depth: point.depth, cold: point.prefillBasis === 'cold' });
    if (p.tps == null) return { why: `no rated ${p.precision.precision.toUpperCase()} throughput for ${unit.label}` };
    return { tps: p.tps, bound: 'compute', precision: p.precision, opsKey: p.opsKey, offload: line.offload?.metrics.includes('prefill') ? line.offload.to : null };
  }
  return { why: `no ceiling for ${point.metric}` };
}

/**
 * The fastest a turn can go at a depth: its new tokens appended to a cached
 * conversation (prefill at the turn's mean depth, which is exact for the
 * attention term since it grows linearly), then its output decoded (at the
 * output's mean depth). Fixed costs (scheduling, sampling, the first kernel
 * launch) are left out, so it is a floor on the turn's time.
 */
export function turnCeiling(m, unit, { cards = 1, mode = 'single', bpw, depth, kvK, kvV, newTokens, outTokens, formatKey, table = null, experts = null, draft = null, weightBytes = null, sparseKv = null }) {
  const p = prefillCeiling(m, unit, { cards, mode, formatKey, depth: depth + newTokens / 2, table, experts, sparseKv, kvK, kvV });
  const d = decodeCeiling(m, unit, { cards, mode, bpw, depth: depth + newTokens + outTokens / 2, kvK, kvV, table, experts, draft, weightBytes, sparseKv });
  if (p?.tps == null || d?.tps == null) return null;
  const ttft = newTokens / p.tps;
  const write = outTokens / d.tps;
  // Copies over the host link, apart from the compute they overlap in the
  // ceiling, for the expected turn (expected.js), at the batches engines use:
  // llama.cpp copies experts for each 512-token n_ubatch by default; the
  // cache is staged once a chunk, and a turn's new tokens are at most
  // 4,096 to a chunk here (1Cat-vLLM's V4.1 handoff ran 8,192-token chunks; Strata chose 3,072).
  const copy = p.cpu?.cap != null ? p.cpu : p.hostKv ?? null;
  const [big, small] = EXPERT_BATCHES;
  const copySeconds = copy ? (copy.experts / Math.min(newTokens, small) + copy.cache / Math.min(newTokens, big)) / (copy.linkGBs * 1e9) : 0;
  return {
    ttft,
    write,
    seconds: ttft + write,
    prefillTps: p.tps,
    decodeTps: d.tps,
    prefillKey: p.opsKey,
    prefillComputeTps: copy ? Math.min(copy.computeTps, p.ssd?.cap ?? Infinity) : p.tps,
    prefillCopySeconds: copySeconds,
    decodeLinkSeconds: d.hostKv?.seconds ?? 0,
  };
}

/**
 * The shortest time to a first token a reading can claim: its prefilled
 * tokens at the prefill ceiling. A cache hit appends `newTokens` at the
 * cached depth; a miss evaluates them all from an empty cache. A session
 * restored from host RAM or disk is a copy, not compute, and gets no floor.
 */
function ttftFloor(m, unit, line, point, cards) {
  if (point.cache === 'restored') return { why: 'a restored session is a copy from host RAM or disk; no floor is modelled for the copy' };
  if (point.newTokens == null) return { why: 'new tokens not recorded' };
  const miss = point.cache === 'miss';
  if (!miss && point.depth == null) return { why: 'cached depth not recorded' };
  const p = miss
    ? prefillCeiling(m, unit, { cards, formatKey: line.quant.key, depth: point.newTokens, cold: true })
    : prefillCeiling(m, unit, { cards, formatKey: line.quant.key, depth: point.depth + point.newTokens / 2 });
  if (p.tps == null) return { why: `no rated ${p.precision.precision.toUpperCase()} throughput for ${unit.label}` };
  return { seconds: point.newTokens / p.tps, bound: 'compute', precision: p.precision, offload: line.offload?.metrics.includes('prefill') ? line.offload.to : null };
}

/** One-sentence reading of an observed/ceiling ratio. */
export function ratioOf(value, ceiling) {
  if (value == null || !(ceiling > 0)) return null;
  return value / ceiling;
}
