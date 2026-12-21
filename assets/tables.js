// DOM rendering for the four tables. Each is a pure function of (model, state).

import { FORMATS, PCIE, carrierHostGBs } from './data.js';
import {
  modelById,
  WEIGHT_FORMATS,
  decodeCeiling,
  prefillCeiling,
  turnCeiling,
  fit,
  cardsToFit,
  splitsEvenly,
  fmtGiB,
  bpwOf,
  KV_BYTES_PER_ELEMENT,
  draftFor,
  tablePlan,
  driveReadSeconds,
  TABLE_BITS,
  HOST_RESERVE_BYTES,
  hasSparseLayers,
  SPARSE_RESIDENT,
  SPARSE_HITS,
} from './ceiling.js';
import { efficiencyFor, expectedTurn } from './expected.js';

/** The lookup-table settings, with the drive resolved; `hostGB` is the host's memory when it is known. */
export const tableSettings = (model, s, hostGB = s.ram ?? null) => ({
  place: s.tables ?? 'ram',
  bits: TABLE_BITS.find(b => b.id === s.tbits)?.bits ?? null,
  hostGB,
  drive: model.driveById?.[s.ssd] ?? model.DRIVES?.[0] ?? null,
});

/**
 * The routed-expert setting, with the host resolved: a system's own host when
 * one is given, else the host platform chosen in the settings (the first listed
 * by default). `hostGB` is the host's memory when it is known.
 */
export const expertSettings = (model, s, { host = null, hostGB = s.ram ?? null } = {}) => ({
  place: s.experts ?? 'gpu',
  host: host ?? model.hostById?.[s.plat] ?? model.HOSTS?.[0] ?? null,
  hostGB,
});

/** The sparse layers' cache setting; `hostGB` is the host's memory when it is known. */
export const sparseKvSettings = (s, { hostGB = s.ram ?? null } = {}) => ({ place: s.skv ?? 'gpu', hostGB });

/** "12 channels of DDR5-6400: 614 GB/s", the theoretical peak (channels x MT/s x 8 bytes). */
export const hostFigures = h => `${h.memory.sockets > 1 ? `${h.memory.sockets} sockets × ` : ''}${h.memory.channels} channels of ${h.memory.type}-${h.memory.mts}: ${sig(h.bandwidthGBs)} GB/s`;

/** "EPYC 9005 at 614 GB/s". */
const hostWords = h => `${esc(h?.short ?? h?.label ?? 'the host')}${h?.bandwidthGBs ? ` at ${n0(h.bandwidthGBs)} GB/s` : ''}`;

/** Where the routed experts sit and whether the host holds them (with any tables there), as one sub-line. */
export function expertLine(f, { hostWord = 'a host', hostGB = null } = {}) {
  const e = f?.experts;
  if (!e) return '';
  if (!e.cpuLayers) return 'experts: all fit in GPU memory';
  const h = f.hostRam;
  const also = [h.kv ? `the ${fmtGiB(h.kv)} sparse-layer cache` : '', h.tables ? `the ${fmtGiB(h.tables)} table` : ''].filter(Boolean).join(' and ');
  const what = `+ ${fmtGiB(e.hostBytes)} of experts (${e.cpuLayers === e.layers ? `all ${e.layers}` : `${e.cpuLayers} of ${e.layers}`} layers) in host RAM${also ? `, with ${also}` : ''}`;
  if (h.holds == null) return `${what}: needs ${hostWord} with ${fmtGiB(h.need + HOST_RESERVE_BYTES)}`;
  return `<span class="${h.holds ? 't-ok' : 't-bad'}">${what}: ${h.holds ? 'fits in' : 'more than'} ${hostWord === 'a host' ? `a ${hostGB} GB host` : `${hostWord}'s ${hostGB.toLocaleString()} GB`}</span>`;
}

/**
 * Where the sparse layers' cache sits, as one sub-line. It carries the host
 * check unless the experts' line already does (`verdict: false`).
 */
export function sparseKvLine(f, { hostWord = 'a host', hostGB = null, verdict = true } = {}) {
  const k = f?.sparseKv;
  if (!k) return '';
  if (!k.moved) return `sparse-layer cache stays in GPU memory: ${esc(k.why)}`;
  const what = `+ ${fmtGiB(k.host)} sparse-layer cache in host RAM, ${tokWord(k.cached)} positions a layer cached in GPU memory`;
  if (!verdict) return what;
  const h = f.hostRam;
  const withTable = h.tables ? `, with the ${fmtGiB(h.tables)} table` : '';
  if (h.holds == null) return `${what}${withTable}: needs ${hostWord} with ${fmtGiB(h.need + HOST_RESERVE_BYTES)}`;
  return `<span class="${h.holds ? 't-ok' : 't-bad'}">${what}${withTable}: ${h.holds ? 'fits in' : 'more than'} ${hostWord === 'a host' ? `a ${hostGB} GB host` : `${hostWord}'s ${hostGB.toLocaleString()} GB`}</span>`;
}

/** What fetching missed positions over the host link does to a decode ceiling, as a sub-line. */
function hostKvDecodeSub(h) {
  if (!h) return '';
  return `<span title="${esc(`The misses a warm 32K pool could not avoid in Strata's run of Flash-Next (${SPARSE_HITS.source}): its measured misses less one fill of the pool`)}">host cache: ${(100 - h.hit * 100).toFixed(1)}% of reads missed, ${us(h.seconds)} a token; every read from host RAM: ${sig(h.allMissTps)}</span>`;
}

/** What running experts on the CPU does to a decode ceiling, as a sub-line. */
function cpuDecodeSub(cpu) {
  if (!cpu) return '';
  if (cpu.unknown) return `CPU experts: ${esc(cpu.unknown)}`;
  // Taking turns differs from the overlapped ceiling only when the GPU has experts of its own to run alongside.
  const turns = cpu.serialTps < cpu.gpuTps && cpu.alongside > 0.01 * cpu.seconds ? `; taking turns: ${sig(cpu.serialTps)}` : '';
  return `CPU experts: ${us(cpu.seconds)} a token${turns}`;
}

const us = sec => (sec >= 1e-3 ? `${(sec * 1e3).toFixed(sec >= 1e-2 ? 0 : 1)} ms` : `${Math.round(sec * 1e6)} µs`);

/** "48 µs a read at QD1, 1.4M IOPS peak". */
export const driveFigures = d => {
  const r = d.randomRead;
  const peak = r.peakIops >= 1e6 ? `${(r.peakIops / 1e6).toFixed(r.peakIops % 1e6 ? 2 : 0).replace(/0$/, '')}M` : `${Math.round(r.peakIops / 1e3)}K`;
  return `${Math.round(r.latencyUs)} µs a read at QD1, ${peak} IOPS peak`;
};

/** "lookup table" at the shipped precision, "lookup table at 8 bits" below it. */
const tableWord = plan => `lookup table${plan.bits < plan.shipped ? ` at ${plan.bits} bits` : ''}`;

/**
 * Where the tables sit and whether the host holds them, as one sub-line (HTML).
 * With experts in host RAM too, `verdict: false` leaves the host check to the experts' line.
 */
export function tableLine(plan, ts, { hostWord = 'a host', verdict = true } = {}) {
  if (!plan) return '';
  const what = `${fmtGiB(plan.bytes)} ${tableWord(plan)}`;
  if (plan.place === 'gpu') return `incl. ${what} in GPU memory`;
  if (plan.place === 'ssd') return `+ ${what} on ${ts.drive ? `the ${esc(ts.drive.short ?? ts.drive.label)}` : 'an SSD, no drive recorded'}`;
  if (!verdict) return `+ ${what} in host RAM`;
  const h = plan.host;
  if (h?.holds == null) return `+ ${what} in host RAM: needs ${hostWord} with ${fmtGiB(plan.bytes + HOST_RESERVE_BYTES)}`;
  return `<span class="${h.holds ? 't-ok' : 'fit-untested'}">+ ${what} in host RAM: ${h.holds ? 'fits in' : 'more than'} ${hostWord === 'a host' ? `a ${ts.hostGB} GB host` : `${hostWord}'s ${ts.hostGB.toLocaleString()} GB`}${h.holds ? '' : '; SSD then'}</span>`;
}

/** The draft, expert and lookup-table parts of a fit, as sub-lines under its GPU figure. */
function fitExtras(f, draft, ts, es, ks) {
  const out = [];
  if (draft?.params && f.draft) out.push(`incl. ${fmtGiB(f.draft)} ${esc(draft.kind === 'mtp' ? 'MTP head' : 'drafter')}`);
  else if (draft?.missing) out.push(esc(draft.missing));
  const cpu = f.experts?.cpuLayers > 0;
  if (f.experts) out.push(expertLine(f, { hostGB: es?.hostGB }));
  if (f.sparseKv) out.push(sparseKvLine(f, { hostGB: ks?.hostGB ?? es?.hostGB, verdict: !cpu }));
  if (f.table) out.push(tableLine(f.table, ts, { verdict: !cpu && !f.sparseKv?.moved }));
  return out;
}

/** What reading the tables from the SSD does to a decode ceiling, as sub-lines. */
function ssdDecodeSubs(ssd) {
  if (!ssd) return [];
  if (ssd.unknown) return [`SSD cost not modelled: ${esc(ssd.unknown)}`];
  const pct = t => Math.round((100 * (ssd.freeTps - t)) / ssd.freeTps);
  const head = ssd.stall > 0 ? `SSD: ${us(ssd.stall)} stall, −${pct(1 / (1 / ssd.freeTps + ssd.stall)) || '<1'}%` : `SSD: reads land in time`;
  const one = ssd.serialStall == null ? '' : ssd.serialStall > 0 ? `one at a time: ${sig(ssd.serialTps)}, −${pct(ssd.serialTps) || '<1'}%` : 'one at a time: no stall either';
  return [head, one].filter(Boolean);
}

const el = id => document.getElementById(id);
export const esc = t => String(t ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const DASH = '<span class="dash">—</span>';
const usd = v => (v == null ? null : `$${Math.round(v).toLocaleString()}`);
const n0 = v => (v == null ? null : Math.round(v).toLocaleString());
const sig = v => (v == null ? null : v >= 100 ? Math.round(v).toLocaleString() : v >= 10 ? v.toFixed(1) : v.toFixed(2));
/** Seconds as a person reads them: 0.42 s, 3.1 s, 47 s, 2.5 min. */
const secs = v =>
  v == null ? null : v >= 120 ? `${(v / 60).toFixed(1)} min` : v >= 10 ? `${Math.round(v)} s` : v >= 1 ? `${v.toFixed(1)} s` : v >= 0.01 ? `${v.toFixed(2)} s` : `${(v * 1000).toFixed(1)} ms`;
const tokWord = n => (n >= 1024 && n % 512 === 0 ? `${n / 1024}K` : n.toLocaleString());

/** 2236 -> 2.2K, 98000 -> 98K, 131072 -> 128K. */
export const fmtDepth = n => {
  if (n == null) return '?';
  if (n < 1000) return String(n);
  const k = n % 1024 === 0 ? n / 1024 : n / 1000;
  return (k < 10 ? String(Math.round(k * 10) / 10) : String(Math.round(k))) + 'K';
};

const FMT_LABEL = { tf32: 'TF32', bf16: 'BF16', fp16: 'FP16', fp8: 'FP8', fp6: 'FP6', fp4: 'FP4', int8: 'INT8', int4: 'INT4' };
const STATE_WORD = { native: 'supported', absent: 'not supported', unknown: 'not sourced' };

export function formatBadges(u) {
  return FORMATS.map(f => {
    const s = u.support[f];
    const why = s.from === 'unit' ? 'set on this card' : s.from === 'rated' ? 'a rated figure exists' : s.from === 'arch' ? `from ${u.archLabel}` : 'no chip generation recorded';
    return `<span class="fmt ${s.state}" title="${esc(`${FMT_LABEL[f]}: ${STATE_WORD[s.state]} (${why})`)}">${FMT_LABEL[f]}</span>`;
  }).join('');
}

// --- 1. Hardware ------------------------------------------------------------

/**
 * Does a unit pass the hardware filter? Also says which formats it passed only
 * as "not sourced". Each numeric filter is [min, max] with null for an open
 * end; a unit with no figure for a bounded quantity drops out, because an
 * unknown bandwidth or price is not one that satisfies the bound.
 */
const within = (v, lo, hi) => (lo == null || (v != null && v >= lo)) && (hi == null || (v != null && v <= hi));
export function unitMatch(u, s) {
  if (s.vendorsOff.has(u.vendor ?? 'Other')) return { ok: false };
  if (!within(u.memoryBandwidthGBs, s.bwMin, s.bwMax)) return { ok: false };
  if (!within(u.memoryGB, s.memMin, s.memMax)) return { ok: false };
  if (!within(u.street, s.priceMin, s.priceMax)) return { ok: false };
  // An unsourced link is not a missing one: say so instead of hiding it silently.
  if (s.formsOff?.has(u.form ?? 'not recorded')) return { ok: false };
  // A card matches when it can run in some group size inside the range: a 3090
  // pairs or runs alone (0 or 2), so [2, 2] keeps it and [4, 6] does not.
  if ((s.linkMin != null || s.linkMax != null) && !u.linkSizes?.some(n => within(n, s.linkMin, s.linkMax))) return { ok: false, linkUnknown: u.linkSizes == null };
  if (!within(u.hostGBs, s.hostMin, s.hostMax)) return { ok: false };
  const unknown = [];
  for (const f of s.fmt) {
    const st = u.formats[f];
    if (st === 'native') continue;
    if (st === 'unknown') {
      unknown.push(f);
      if (s.fmtUnknownOk) continue;
    }
    return { ok: false, unknown, onlyUnknown: st === 'unknown' && unknown.length > 0 };
  }
  return { ok: true, unknown };
}

const UNOFFICIAL_TIP = "Not the vendor's rating for this card: worked out from other figures, or a third party's. The card's compute note in data/compendium.json says which.";

/** The sub-line that says a figure is one of a board's several GPUs. */
const perGpu = (u, text) => (u.gpus > 1 ? `<span class="sub">${esc(text)}</span>` : '');

const HW_COLS = (prec) => [
  { key: 'label', label: 'Unit', cls: 'lbl', sort: u => u.label, cell: u => `<td class="lbl"><span>${esc(u.label)}</span><span class="sub">${esc(u.archLabel ?? 'generation not recorded')}${u.released ? ` · ${u.released}` : ''}</span></td>` },
  { key: 'mem', label: 'Memory GB', sort: u => u.memoryGB, cell: u => `<td class="num">${u.memoryGB ?? DASH}${perGpu(u, `per GPU · ${u.gpus} per board`)}</td>` },
  { key: 'bw', label: 'Bandwidth GB/s', sort: u => u.memoryBandwidthGBs, cell: u => `<td class="num">${n0(u.memoryBandwidthGBs) ?? DASH}${perGpu(u, 'per GPU')}</td>` },
  { key: 'fmts', label: 'Matrix formats', cls: 'lbl', cell: u => `<td class="lbl fmts">${formatBadges(u)}</td>` },
  {
    key: 'prec',
    label: `${FMT_LABEL[prec] ?? prec.toUpperCase()} dense`,
    sort: u => u.compute?.values?.[prec],
    cell: u => {
      const d = u.compute?.values?.[prec];
      const sp = u.compute?.values?.[`${prec}:sparse`];
      const vec = u.compute?.values?.[`${prec}:vector`];
      if (d == null && sp == null && vec == null) return `<td class="num">${DASH}</td>`;
      const off = k => (u.compute.unofficial?.includes(k) ? `<span title="${esc(UNOFFICIAL_TIP)}">*</span>` : '');
      return `<td class="num">${d ?? DASH}${d != null ? off(prec) : ''}${sp != null ? `<span class="sub">${sp}${off(`${prec}:sparse`)} sparse</span>` : ''}${vec != null ? `<span class="sub" title="Shader-ALU rate: this card has no matrix units">${vec}${off(`${prec}:vector`)} vector</span>` : ''}</td>`;
    },
  },
  {
    key: 'host',
    label: 'Form · host link',
    sort: u => u.hostGBs,
    cell: u => {
      const f = u.formFactor;
      const h = u.hostLink;
      const form = f ? (f.name === 'integrated' ? 'integrated' : f.name) : '?';
      const tip = [f?.note, h?.note].filter(Boolean).join(' ');
      const link = h
        ? `PCIe ${h.gen}.0 ×${h.lanes} · ${u.hostGBs >= 10 ? Math.round(u.hostGBs) : u.hostGBs.toFixed(1)} GB/s`
        : f?.name === 'integrated' ? 'no PCIe link' : 'link not sourced';
      return `<td class="num"${tip ? ` title="${esc(tip)}"` : ''}>${esc(form)}<span class="sub">${esc(link)}</span></td>`;
    },
  },
  {
    key: 'link',
    label: 'Direct link',
    sort: u => u.link,
    cell: u => {
      const l = u.peerLink;
      if (!l) return `<td class="num" title="Not yet sourced">?</td>`;
      const tip = [l.fabric, l.topology, l.note].filter(Boolean).join('. ');
      if (!l.maxCards) return `<td class="num"${tip ? ` title="${esc(tip)}"` : ''}>none</td>`;
      const all = [...(l.options ?? []), l.maxCards].sort((a, b) => a - b);
      const sizes = all.length > 1 ? `${all.slice(0, -1).join(', ')} or ${all.at(-1)}` : `${all[0]}`;
      return `<td class="num link" title="${esc(tip)}">${sizes} ${u.gpus > 1 ? 'GPUs' : 'cards'}<span class="sub">${esc(l.fabric ?? '')}</span></td>`;
    },
  },
  { key: 'tdp', label: 'TDP W', sort: u => u.tdpW, cell: u => `<td class="num">${u.tdpW ?? DASH}</td>` },
  {
    key: 'street',
    label: 'Street',
    sort: u => u.street,
    cell: u => `<td class="num">${usd(u.street) ?? DASH}${u.pricing?.street?.asOf ? `<span class="sub">${esc(u.pricing.street.asOf)}${u.gpus > 1 ? ' · per board' : ''}</span>` : ''}${u.street != null ? adapterSub(u) : ''}</td>`,
  },
  // A multi-GPU board's whole memory and bandwidth against its price, a module's with its adapter.
  { key: 'perGB', label: '$ per GB', sort: u => (u.priceEach && u.memoryGB ? u.priceEach / (u.memoryGB * u.gpus) : null), cell: u => `<td class="num">${u.priceEach && u.memoryGB ? usd(u.priceEach / (u.memoryGB * u.gpus)) : DASH}</td>` },
  {
    key: 'bwPerK',
    label: 'GB/s per $1k',
    sort: u => (u.priceEach && u.memoryBandwidthGBs ? (u.memoryBandwidthGBs * u.gpus) / (u.priceEach / 1000) : null),
    cell: u => `<td class="num">${u.priceEach && u.memoryBandwidthGBs ? n0((u.memoryBandwidthGBs * u.gpus) / (u.priceEach / 1000)) : DASH}</td>`,
  },
];

const FIT_WORDS = { verified: 'known to work on it', reported: 'reported to work on it', untested: 'not yet tried on it' };

/** The adapter an SXM or OAM module is priced with, as a sub-line; `count` adapters when more than one. */
function adapterSub(u, count = 1) {
  const a = u.adapter;
  if (!a) return '';
  if (a.usd == null) return `<span class="sub t-warn" title="No one-module ${esc(a.socket)} board is priced in the carrier catalog, so this is the module alone.">no ${esc(a.socket)} adapter priced</span>`;
  const tip = `${a.label}, the cheapest priced one-module board for ${a.socket}; this module is ${FIT_WORDS[a.status] ?? 'not listed on it'}. No heatsink, host or riser is counted.`;
  return `<span class="sub" title="${esc(tip)}">+ ${count > 1 ? `${count} × ` : ''}${usd(a.usd)} adapter</span>`;
}

/** Missing values sort last in both directions: an unknown figure is not a zero one. */
function sortRows(rows, col, dir) {
  const k = dir === 'desc' ? -1 : 1;
  return rows.slice().sort((a, b) => {
    const x = col.sort(a);
    const y = col.sort(b);
    if (x == null && y == null) return 0;
    if (x == null) return 1;
    if (y == null) return -1;
    return (typeof x === 'string' ? x.localeCompare(y) : x - y) * k;
  });
}

export function renderHardwareTable(model, state, matches) {
  const cols = HW_COLS(state.scatterPrec);
  const active = cols.find(c => c.key === state.hwSort.key && c.sort) ?? cols.find(c => c.key === 'bw');
  el('hwTable').querySelector('thead tr').innerHTML = cols
    .map(c => {
      const on = c === active;
      const cls = [c.cls, c.sort ? 'sortable' : null, on ? 'sorted' : null].filter(Boolean).join(' ');
      const arrow = on ? (state.hwSort.dir === 'desc' ? ' ↓' : ' ↑') : '';
      return `<th${cls ? ` class="${cls}"` : ''}${c.sort ? ` data-sortkey="${c.key}" title="Sort by ${esc(c.label)}"` : ''}>${esc(c.label)}${arrow}</th>`;
    })
    .join('');
  const rows = sortRows(model.UNITS.filter(u => matches.get(u.id).ok), active, state.hwSort.dir);
  el('hwTable').querySelector('tbody').innerHTML = rows.length
    ? rows.map(u => `<tr>${cols.map(c => c.cell(u)).join('')}</tr>`).join('')
    : `<tr><td class="lbl" colspan="${cols.length}" style="color:var(--muted);padding:16px">No unit passes every filter. Loosen one above.</td></tr>`;
  el('hwNote').textContent =
    `Throughput in 10¹² ops/sec at the precision chosen for the chart; "sparse" is the 2:4 structured-sparsity rate vendors often quote unlabelled, and "vector" is a shader-ALU rate on a card with no matrix units. ` +
    `* marks a figure the vendor never published for that card, worked out from its other figures or taken from a third party; ceilings resting on one say "unofficial". ` +
    `GeForce cards' FP16 figures assume FP16 accumulate; with FP32 accumulate they run at half that rate, so read them as the generous case. ` +
    `Form · host link gives the GPU's form factor and its PCIe link to the host, with the per-direction throughput that bounds all-reduce over PCIe (PCIe 4.0 ×16 is 31.5 GB/s each way). ` +
    `Direct link is the largest group of these cards that exchange data without going through PCIe (NVLink, Infinity Fabric, Xe Link), on a vendor bridge or baseboard; hover for the fabric and topology, and "?" means not yet sourced. ` +
    `$ per GB and GB/s per $1k use the dated street price, plus, for an SXM or OAM module, the cheapest priced one-module PCIe adapter for its socket (hover the price for which, and whether the module is known to work on it; no heatsink is counted). Blanks sort last in both directions. Click a heading to sort.`;
}

// --- 2. Ceilings ------------------------------------------------------------

/** Every ceiling figure for one unit at the calculator's settings, and, given the ledger's efficiency index, the expected turn. */
export function ceilingRow(m, u, s, efficiency = null) {
  const { bpw } = bpwOf(s.weights);
  const draft = draftFor(s.model, s.spec);
  const table = tablePlan(m, s.ts ?? {});
  const kv = { kvK: s.kv, kvV: s.kv, draft: draft?.params ? draft : null, table, experts: s.es ?? null, sparseKv: s.ks ?? null };
  const auto = s.cards === 'auto';
  const n = auto ? cardsToFit(m, u, { mode: s.split, bpw, depth: s.depth, ...kv }) : Number(s.cards);
  if (n == null) return { u, n: null };
  const mode = n === 1 ? 'single' : s.split;
  const f = fit(m, u, { cards: n, mode, bpw, depth: s.depth, ...kv });
  const d = decodeCeiling(m, u, { cards: n, mode, bpw, depth: s.depth, ...kv });
  const p = prefillCeiling(m, u, { cards: n, mode, formatKey: s.weights, depth: s.depth, table, experts: f?.experts ?? null, sparseKv: s.ks ?? null, kvK: s.kv, kvV: s.kv });
  const turn = turnCeiling(m, u, { cards: n, mode, bpw, depth: s.depth, ...kv, experts: f?.experts ?? null, newTokens: s.turnIn, outTokens: s.turnOut, formatKey: s.weights });
  // GPUs on a multi-GPU board are bought a board at a time; a module with its adapter.
  const each = u.priceEach ?? u.street;
  const cost = each != null ? each * Math.ceil(n / u.gpus) : null;
  const eff = efficiency ? efficiencyFor(efficiency, { unit: u, model: s.model, cards: n, precision: turn?.prefillKey ?? p?.opsKey ?? null }) : null;
  const expected = eff ? expectedTurn(turn, eff, { newTokens: s.turnIn, outTokens: s.turnOut }) : null;
  const turnsPerK = expected && cost ? 3600 / expected.seconds / (cost / 1000) : null;
  return { u, n, mode, fit: f, draft, ts: s.ts, es: s.es, ks: s.ks, decode: d?.tps ?? null, ssd: d?.ssd ?? null, cpu: d?.cpu ?? null, hostKv: d?.hostKv ?? null, prefill: p, turn, eff, expected, cost, turnsPerK };
}

/** What copying CPU-held experts to the GPU for each prompt batch does to prefill, as sub-lines. */
function cpuPrefillSub(cpu) {
  if (!cpu) return '';
  if (cpu.unknown) return `<span class="sub">CPU experts: ${esc(cpu.unknown)}</span>`;
  return copySub(cpu, cpu.cache ? 'expert and cache copies' : 'expert copies');
}

/** A cap from copies over the host link at the ceiling's batch size, with llama.cpp's default beside it. */
function copySub(c, what) {
  const k = b => `${(b / 1024).toFixed(b % 1024 ? 1 : 0)}K`;
  return `<span class="sub">${c.bound ? `${what} at ${k(c.batch)}-token batches cap it; compute ${n0(c.computeTps)}` : `${what} at ${k(c.batch)}-token batches allow ${n0(c.cap)}`}</span><span class="sub">${c.small}-token batches: ${n0(c.smallCap)}</span>`;
}

/** What the SSD does to a prefill ceiling, as a sub-line. */
function ssdPrefillSub(ssd) {
  if (!ssd) return '';
  if (ssd.unknown) return `<span class="sub">SSD cost not modelled: ${esc(ssd.unknown)}</span>`;
  return `<span class="sub">${ssd.bound ? `SSD-capped; compute ${n0(ssd.computeTps)}` : `SSD allows ${n0(ssd.cap)}`}</span><span class="sub">one at a time: ${n0(ssd.serialCap)}</span>`;
}

/** Where an expected share comes from, in a few words. */
function levelWords(x, m, u) {
  if (!x) return 'no readings';
  return {
    model: `this card with ${m.label}`,
    unit: 'this card, other models',
    'chip-model': `the same chip (${x.via}) with ${m.label}`,
    chip: `the same chip (${x.via}), any model`,
    arch: `${u.archLabel ?? 'same-generation'} cards`,
    ledger: 'borrowed from every card',
    'ledger-single': 'borrowed from one-card rigs',
  }[x.level];
}

/** Whether either expected share is borrowed from every card rather than this card, its chip or its generation. */
export const borrowedShares = eff => /^ledger/.test(eff?.decode?.level ?? '') || /^ledger/.test(eff?.prefill?.level ?? '');

/** The expected-turn cell: the time, its split, and where its shares come from. */
function expectedCell(r, m) {
  const x = r.expected;
  if (!x) return `<td class="lbl">${DASH}</td>`;
  const { decode, prefill, fixed } = r.eff;
  const p = v => `${Math.round(v * 100)}%`;
  const said = (name, e) => `${name} at ${p(e.share)} of its ceiling: the median of ${e.lines} line${e.lines === 1 ? '' : 's'} (${e.readings} reading${e.readings === 1 ? '' : 's'}), ${levelWords(e, m, r.u)}${e.converted ? `; ${e.converted} of them ran at another precision and are converted through the throughput they reached` : ''}.`;
  const title = [said('Decode', decode), said('Prefill', prefill), fixed.n ? `Plus ${secs(fixed.seconds)} a turn: the median fixed cost of ${fixed.n} first tokens measured on cache hits, less their prefill.` : ''].filter(Boolean).join(' ');
  const where = decode.level === prefill.level ? levelWords(decode, m, r.u) : `decode: ${levelWords(decode, m, r.u)}; prefill: ${levelWords(prefill, m, r.u)}`;
  const borrowed = borrowedShares(r.eff);
  return `<td class="lbl" title="${esc(title)}"><span class="num">${secs(x.seconds)}</span><span class="sub">first token ${secs(x.ttft)} · writing ${secs(x.write)}</span><span class="sub">decode ${p(decode.share)} · prefill ${p(prefill.share)} of ceiling</span><span class="sub${borrowed ? ' t-warn' : ''}">${esc(where)}</span></td>`;
}

const barCell = (v, max, extra = '') =>
  v == null
    ? `<td class="lbl">${DASH}${extra}</td>`
    : `<td class="lbl"><div class="bar"><span class="v">${sig(v)}</span><span class="track"><span class="fill" style="width:${Math.max(1, (100 * v) / max).toFixed(1)}%"></span></span></div>${extra}</td>`;

export function renderCeilingTable(model, state, units) {
  const m = modelById(state.model);
  const tb = el('ceilTable').querySelector('tbody');
  if (!m?.params?.active) {
    tb.innerHTML = `<tr><td class="lbl" colspan="9">No parameter count recorded for this model.</td></tr>`;
    return;
  }
  const ts = tableSettings(model, state);
  const es = expertSettings(model, state);
  const ks = sparseKvSettings(state);
  const rows = units.filter(u => u.memoryBandwidthGBs).map(u => ceilingRow(m, u, { ...state, ts, es, ks }, model.EFFICIENCY));
  const fitting = rows.filter(r => r.n != null && r.fit?.fits);
  const tight = rows.filter(r => r.n != null && !r.fit?.fits);
  const none = rows.filter(r => r.n == null);
  const max = Math.max(...rows.map(r => r.decode ?? 0), 1);
  const byDecode = (a, b) => (b.decode ?? -1) - (a.decode ?? -1);
  const byValue = (a, b) => b.turnsPerK - a.turnsPerK;
  // Value is ranked only where both shares come from this card, its chip or its
  // generation. A borrowed share is every card's median, and a card nobody has
  // measured would otherwise rank on other cards' readings and its own low price.
  const valued = fitting.filter(r => r.turnsPerK != null);
  const ranked = valued.filter(r => !borrowedShares(r.eff)).sort(byValue);
  const unranked = valued.filter(r => borrowedShares(r.eff)).sort(byValue);
  ranked.forEach((r, i) => { r.valueRank = i + 1; });
  const valueCell = r => {
    if (r.turnsPerK == null) return `<td class="num">${DASH}</td>`;
    if (r.valueRank) return `<td class="num">${sig(r.turnsPerK)}<span class="sub">#${r.valueRank} of ${ranked.length}</span></td>`;
    if (!r.fit?.fits) return `<td class="num">${sig(r.turnsPerK)}</td>`;
    return `<td class="num" title="Not ranked: at least one of this row's shares is borrowed from every card, with nothing measured on this card, its chip or its generation."><span class="muted">${sig(r.turnsPerK)}</span><span class="sub t-warn">not ranked · borrowed</span></td>`;
  };
  const priceCell = r => {
    const boards = Math.ceil(r.n / r.u.gpus);
    return `<td class="num">${usd(r.cost) ?? DASH}${r.cost != null ? adapterSub(r.u, boards) : ''}</td>`;
  };
  for (const th of el('ceilTable').querySelectorAll('th[data-csort]')) {
    const on = th.dataset.csort === state.ceilSort;
    th.classList.toggle('sorted', on);
    th.querySelector('.arrow').textContent = on ? ' ↓' : '';
  }

  const row = r => {
    const u = r.u;
    if (r.n == null) {
      return `<tr><td class="lbl">${esc(u.label)}<span class="sub">${esc(u.archLabel ?? '')}</span></td><td class="num">${DASH}</td>` +
        `<td class="lbl t-bad" colspan="7">Does not fit in 8 cards at this depth.</td></tr>`;
    }
    const f = r.fit;
    const mem = f
      ? `<td class="lbl"><span class="${f.fits ? 't-ok' : 't-bad'}">${f.fits ? 'fits' : 'does not fit'}</span><span class="sub">needs ${fmtGiB(f.need)} of ${fmtGiB(f.have)}${f.replicate > 1 ? ` · KV ×${f.replicate} replicated` : ''}</span>${fitExtras(f, r.draft, r.ts, r.es, r.ks).map(x => `<span class="sub tline">${x}</span>`).join('')}</td>`
      : `<td class="lbl">${DASH}</td>`;
    const prec = r.prefill.precision;
    const pre = r.prefill.tps == null
      ? `<td class="lbl">${DASH}<span class="sub">no rated ${prec.precision.toUpperCase()} figure</span></td>`
      : `<td class="lbl"><span class="num">${n0(r.prefill.tps)}</span><span class="sub" title="${esc(prec.note)}">${prec.precision.toUpperCase()}${prec.vector ? ' vector' : ''}${prec.grounded ? '' : ' · assumed'}${prec.unofficial ? ' · unofficial' : ''}</span>${cpuPrefillSub(r.prefill.cpu)}${r.prefill.hostKv ? copySub(r.prefill.hostKv, 'cache copies') : ''}${ssdPrefillSub(r.prefill.ssd)}</td>`;
    const t = r.turn;
    const turnCell = t
      ? `<td class="lbl"><span class="num">${secs(t.seconds)}</span><span class="sub">first token ${secs(t.ttft)}</span><span class="sub">writing ${secs(t.write)}</span></td>`
      : `<td class="lbl">${DASH}</td>`;
    const modeWord = r.n === 1 ? '' : r.mode === 'tensor' ? (splitsEvenly(m, r.n) ? 'tensor parallel' : `tensor parallel · ${m.heads} heads don't split ${r.n} ways`) : 'layer split';
    const boards = Math.ceil(r.n / u.gpus);
    const boardWord = u.gpus > 1 ? `GPU${r.n > 1 ? 's' : ''} on ${boards} board${boards > 1 ? 's' : ''}` : '';
    return (
      `<tr${f && !f.fits ? ' style="opacity:.55"' : ''}>` +
      `<td class="lbl">${esc(u.label)}<span class="sub">${esc(u.archLabel ?? '')}</span></td>` +
      `<td class="num">${r.n}<span class="sub">${[boardWord, modeWord].filter(Boolean).join(' · ')}</span></td>` +
      mem +
      barCell(r.decode, max, [cpuDecodeSub(r.cpu), hostKvDecodeSub(r.hostKv), ...ssdDecodeSubs(r.ssd)].filter(Boolean).map(x => `<span class="sub">${x}</span>`).join('')) +
      pre +
      turnCell +
      expectedCell(r, m) +
      priceCell(r) +
      valueCell(r) +
      '</tr>'
    );
  };
  const divider = (text, tip) => `<tr><td class="grp" colspan="9" title="${esc(tip)}">${esc(text)}</td></tr>`;
  const ordered = state.ceilSort === 'value'
    ? [
        ...ranked.map(row),
        ...(unranked.length
          ? [divider(`Not ranked · ${unranked.length} on borrowed shares`, 'Each of these rows takes at least one share from every card, with nothing measured on its own chip or generation. They are sorted by value all the same.'), ...unranked.map(row)]
          : []),
        ...fitting.filter(r => r.turnsPerK == null).sort(byDecode).map(row),
        ...tight.sort(byDecode).map(row),
        ...none.map(row),
      ]
    : [...fitting.sort(byDecode), ...tight.sort(byDecode), ...none].map(row);
  tb.innerHTML =
    ordered.join('') ||
    `<tr><td class="lbl" colspan="9" style="color:var(--muted);padding:16px">No unit in scope has a bandwidth figure.</td></tr>`;

  const w = WEIGHT_FORMATS[state.weights];
  const beyond = m.maxPositions && state.depth > m.maxPositions
    ? `${fmtDepth(state.depth)} is beyond ${m.label}'s ${m.maxPositions.toLocaleString()}-token context window, so these rows are arithmetic only. `
    : '';
  el('ceilNote').textContent =
    beyond +
    `Decode: tokens/sec for one stream, one token per pass, at ${fmtDepth(state.depth)} deep. ` +
    `Prefill: tokens/sec appended to a cached conversation at that depth, at the precision shown (hover for the kernel finding; "assumed" means no grounded finding, FP16 used; "unofficial" means the rate is not the vendor's own figure for that card). ` +
    `Turn ceiling: the fastest a turn can go at that depth, ${tokWord(state.turnIn)} new tokens appended (the first token waits on these) and ${tokWord(state.turnOut)} written back; fixed costs such as scheduling are left out. A cold prompt, prefilled from nothing, happens only when the cache is missed. ` +
    `Expected turn: the same turn with each ceiling scaled by the share of it recorded readings reach (the median serving line, from this card with this model if any, else this card, else its chip generation, else every card, marked as borrowed), plus the fixed cost measured on cache-hit first tokens; hover for the counts. It is only as good as the readings behind it. ` +
    `Weights at ${w.label}${w.bpw ? ` ≈ ${w.bpw} bits per weight` : ''}; ${state.cards === 'auto' ? 'cards: the fewest of 1, 2, 4 or 8 that fit' : `${state.cards} card${state.cards === '1' ? '' : 's'} each`}. ` +
    (es.place !== 'gpu'
      ? `Routed experts: ${es.place === 'cpu' ? 'all' : 'what does not fit'} in host RAM, computed by ${es.host ? `the ${hostWords(es.host)}` : 'a host with no bandwidth recorded'}; the GPU's own experts are taken to run alongside the CPU's, and taking turns, as llama.cpp does by default, is shown beside it. ${m.moe?.routed ? '' : `${m.label} records no routed-expert weights, so they stay on the GPUs. `}`
      : '') +
    (ks.place === 'host'
      ? hasSparseLayers(m)
        ? `Sparse-layer cache: every position in host RAM, ${tokWord(SPARSE_RESIDENT)} positions of each layer and the indexer's keys in GPU memory. A step's selected positions outside that cache cross each card's host link before the layer attends, none up to the cache's size, then the misses Strata's run of Flash-Next could not have avoided by warming its pool (hover the decode figure); link latency is left out. Each prompt batch copies the layer's rows outside the cache, as 1Cat-vLLM's DeepSeek V4.1 build stages them. A machine whose GPU uses host memory has nothing to move. `
        : `Sparse-layer cache: ${m.label} has no block-sparse layers, so the setting changes nothing here. `
      : '') +
    `Price is the cards at their dated street price; an SXM or OAM module adds the cheapest priced one-module PCIe adapter for its socket (hover for which), and nothing else: no host, heatsink, riser, bridge or multi-module board. ` +
    `Turns/h per $1k is expected turns an hour for each $1,000 of that price. It is ranked only where both shares behind the expected turn come from this card, its chip or its generation; a row borrowing a share from every card shows its figure unranked, because its value would rest on other cards' readings. Click the Decode ceiling or Turns/h per $1k heading to sort by it.`;
}

// --- 3. Observations --------------------------------------------------------

const PROV_TITLE = {
  witnessed: 'The maintainer personally saw this hardware produce these numbers.',
  reported: "Someone else's account, included because nothing gives a specific reason to doubt it.",
};
const provChips = p =>
  `<span class="prov" title="${esc(p.source)}">${esc(p.kind)}${p.reproduced === false ? ' · unreproduced' : p.reproduced ? ' · reproduced' : ''}</span>` +
  `<span class="prov ${p.attestation}" title="${esc(PROV_TITLE[p.attestation] + (p.note ? ` ${p.note}` : ''))}">${p.attestation}</span>`;

/** A line's tested cache reuse in a few words: what was reused, recomputed and not tried. */
function reuseWords(r) {
  const cases = { extension: 'extending', rollback: 'rolling back', toolsChange: 'changing tools' };
  const by = state => Object.keys(cases).filter(k => r[k] === state).map(k => cases[k]);
  return [
    by('reused').length ? `${by('reused').join(', ')} reused` : '',
    by('recomputed').length ? `${by('recomputed').join(', ')} recomputed` : '',
    r.offload === 'none' ? 'no offload' : r.offload !== 'untested' ? `evicted to ${r.offload}` : '',
    by('untested').length || r.offload === 'untested' ? `${[...by('untested'), ...(r.offload === 'untested' ? ['offload'] : [])].join(', ')} untested` : '',
  ].filter(Boolean).join(' · ');
}

const rigLabel = (model, rig) => rig.units.map(c => `${c.count}× ${model.unitById[c.unit]?.label ?? c.unit}`).join(' + ');

function lineHead(model, l) {
  const m = modelById(l.model);
  const q = l.quant;
  const { bpw } = bpwOf(q.key, q.bpw);
  const weights = [esc(q.format), bpw ? `${sig(bpw)} bpw${q.bpw ? '' : ' (typical)'}` : '', q.readPerToken ? `${(q.readPerToken.bytes / 1e9).toFixed(2)} GB read a step` : '', q.kld ? `KLD ${q.kld.code} code / ${q.kld.prose} prose` : '']
    .filter(Boolean)
    .join(' · ');
  const kv = l.kvCache ? `${esc(l.kvCache.k)}/${esc(l.kvCache.v)}` : 'not recorded';
  const engine = [l.engine.name, l.engine.version, l.engine.lineage, l.engine.note].filter(Boolean).map(esc).join(' · ');
  const split = l.parallel ? `${l.parallel.mode === 'tensor' ? 'tensor parallel' : 'layer split'}` : l.rig.units.reduce((n, u) => n + u.count, 0) > 1 ? 'not recorded' : '';
  const when = l.observed ? `observed ${esc(l.observed)}` : `recorded ${esc(l.recorded)} (no date from the source)`;
  const details = [
    l.modelNote,
    l.rig.note,
    l.note,
    ...(l.hazards ?? []).map(h => `Hazard: ${h}`),
    `Source: ${l.provenance.source}`,
  ].filter(Boolean);
  return (
    `<tr class="line-head"><td colspan="5">` +
    `<div class="title">${esc(l.label)}${l.status === 'withdrawn' ? ' <span class="t-bad">withdrawn</span>' : ''}</div>` +
    `<div class="meta">` +
    `<span><b>${esc(m?.label ?? openModelLabel(model, l) ?? 'model not recorded')}</b></span>` +
    `<span>on <b>${esc(rigLabel(model, l.rig))}</b>${split ? ` · ${split}` : ''}</span>` +
    `<span>${engine}</span>` +
    `<span>weights ${weights}</span>` +
    `<span>KV ${kv}</span>` +
    (l.reuse ? `<span title="${esc(l.reuse.note ?? '')}">cache reuse: ${reuseWords(l.reuse)}</span>` : '') +
    (l.spec ? `<span>spec ${esc(l.spec.method)}${l.spec.draftN ? ` n=${l.spec.draftN}` : ''}</span>` : '') +
    `<span>${when}</span>` +
    `<span>${provChips(l.provenance)}</span>` +
    `</div>` +
    `<details><summary>${details.length} note${details.length === 1 ? '' : 's'}</summary><ul>${details.map(d => `<li>${esc(d)}</li>`).join('')}</ul></details>` +
    `</td></tr>`
  );
}

function pointRow(l, r) {
  const what =
    r.metric === 'decode'
      ? 'Decode'
      : r.metric === 'ttft'
        ? `First token, ${r.cache === 'hit' ? 'cache hit' : r.cache === 'miss' ? 'cache missed' : 'session restored'}${r.newTokens != null ? `, ${r.newTokens.toLocaleString()} new token${r.newTokens === 1 ? '' : 's'}` : ''}`
        : `Prefill${r.prefillBasis === 'cold' ? ', cold' : ', new tokens'}`;
  const at = r.depth == null ? 'depth not recorded' : `at ${fmtDepth(r.depth)}`;
  const streams = r.streams > 1 ? ` · ${r.streams} streams, ${r.basis === 'aggregate' ? 'total' : 'each'}` : '';
  const spec = r.spec === 'off' ? ' · spec off' : '';
  const value = r.metric === 'ttft' ? (r.range ? `${secs(r.range[0])}–${secs(r.range[1])}` : secs(r.value)) : r.range ? `${r.range[0]}–${r.range[1]}` : sig(r.value);
  const c = r.ceiling;
  const specOn = c.speculative;
  const offload = c.offload;
  let share = `<td class="lbl"><span class="sub">${esc(c.why ?? '')}</span></td>`;
  if (r.ratio != null) {
    const pct = r.ratio * 100;
    const cls = specOn || offload ? 'spec' : pct > 105 ? 'over' : '';
    share =
      `<td class="lbl"><div class="bar"><span class="v">${pct >= 10 ? Math.round(pct) : pct.toFixed(1)}%</span><span class="track"><span class="fill ${cls}" style="width:${Math.min(100, Math.max(1, pct)).toFixed(1)}%"></span></span>${specOn ? '<span class="specmark" title="Speculative decoding was on: more than one token per pass is possible, so this can legitimately exceed the ceiling">spec</span>' : ''}${offload ? `<span class="specmark" title="${esc(`Part of this ran on the ${offload}, which the ceiling does not count, so it can legitimately exceed the ceiling`)}">offload</span>` : ''}</div>` +
      (r.depth == null && r.metric === 'decode' ? '<span class="sub">vs the empty-context ceiling, so at least this</span>' : '') +
      (r.range ? '<span class="sub">top of the range</span>' : '') +
      '</td>';
  }
  const notes = [
    r.confidence === 'm~' ? 'secondary or anecdotal source' : '',
    r.depthNote ?? '',
    r.newTokensNote ?? '',
    r.metric === 'ttft' && r.ratio != null ? 'share: the floor over the reading, since lower is better; on a short turn it is mostly fixed costs' : '',
    c.assumedKv && r.metric === 'decode' ? 'KV format not recorded: 16-bit assumed' : '',
    c.weightsOnly ? 'ceiling from the labelled size alone, weights only' : '',
    r.acceptance != null ? `draft acceptance ${r.acceptance}` : '',
    r.note ?? '',
  ].filter(Boolean);
  return (
    `<tr class="pt">` +
    `<td class="lbl">${what} ${at}${streams}${spec}</td>` +
    `<td class="num">${value}</td>` +
    `<td class="num">${c.seconds ? `≥ ${secs(c.seconds)}` : c.tps ? sig(c.tps) : DASH}${c.precision ? `<span class="sub">${c.precision.precision.toUpperCase()}${c.precision.vector ? ' vector' : ''}${c.precision.grounded ? '' : ' assumed'}${c.precision.unofficial ? ' unofficial' : ''}</span>` : ''}</td>` +
    share +
    `<td class="lbl wrap" style="min-width:220px;max-width:380px;font-size:11.5px;color:var(--muted)">${notes.map(esc).join('<br>')}</td>` +
    `</tr>`
  );
}

// A line whose model the calculator has no shape for can still name it, by its
// entry in the open-model table.
export const openModelLabel = (model, l) => (l.openModel ? model.raw.openModels?.find(o => o.id === l.openModel)?.label ?? null : null);

export function obsMatches(l, r, s) {
  if (s.obsDevice && !l.rig.units.some(u => u.unit === s.obsDevice)) return false;
  const named = l.model ?? l.openModel ?? null;
  if (s.obsModel === '__none' ? named != null : s.obsModel && named !== s.obsModel) return false;
  if (s.obsMetric !== 'all' && r.metric !== s.obsMetric) return false;
  if (s.obsProv !== 'all' && l.provenance.attestation !== s.obsProv) return false;
  // Speculation is a property of decode; prefill readings pass either way.
  if (s.obsSpec !== 'all' && r.metric === 'decode') {
    const on = !!l.spec && l.spec.method !== 'none' && r.spec !== 'off';
    if (on !== (s.obsSpec === 'on')) return false;
  }
  return true;
}

export function renderObservations(model, state) {
  const order = (a, b) => (b.observed ?? b.recorded).localeCompare(a.observed ?? a.recorded) || a.label.localeCompare(b.label);
  let lines = 0;
  let points = 0;
  const html = [];
  for (const l of model.LINES.slice().sort(order)) {
    const pts = l.points.filter(r => obsMatches(l, r, state));
    if (!pts.length) continue;
    lines++;
    points += pts.length;
    html.push(lineHead(model, l), ...pts.map(r => pointRow(l, r)));
  }
  el('obsTable').querySelector('tbody').innerHTML =
    html.join('') || `<tr><td class="lbl" colspan="5" style="color:var(--muted);padding:16px">No reading matches these filters.</td></tr>`;
  const all = model.LINES.reduce((n, l) => n + l.points.length, 0);
  const withCeil = model.LINES.reduce((n, l) => n + l.points.filter(p => p.ratio != null).length, 0);
  el('obsSummary').innerHTML = `<b>${points}</b> of ${all} readings in <b>${lines}</b> serving lines. ${withCeil} of the ${all} have a ceiling to compare against; the rest say why not.`;
  el('obsNote').textContent =
    'Newest first, by the source’s own date where it gave one, else the date the reading entered this page. ' +
    'Ceilings use the line’s own recorded bits per weight where it has one, else the typical width of its format.';
}

// --- 4. Rigs under consideration --------------------------------------------

/**
 * A rig's sources as links: an entry that starts with an https URL links to
 * it by host name, with the whole entry (URL and quote) as the hover text;
 * anything else is shown as text. Entries sharing a URL become one link whose
 * hover text holds each of them. Empty when there are none.
 */
function sourceLinks(entries) {
  const byUrl = new Map();
  const items = [];
  for (const s of entries.filter(Boolean)) {
    const m = /^(https:\/\/\S+)/.exec(s);
    let host = null;
    try {
      host = m && new URL(m[1]).hostname.replace(/^www\./, '');
    } catch {
      host = null;
    }
    if (!host) {
      items.push({ text: s.length > 90 ? `${s.slice(0, 88)}…` : s, titles: [s] });
      continue;
    }
    if (byUrl.has(m[1])) byUrl.get(m[1]).titles.push(s);
    else {
      const item = { url: m[1], text: host, titles: [s] };
      byUrl.set(m[1], item);
      items.push(item);
    }
  }
  const html = items.map(i =>
    i.url
      ? `<a href="${esc(i.url)}" title="${esc(i.titles.join('\n\n'))}" rel="noopener noreferrer">${esc(i.text)}</a>`
      : `<span title="${esc(i.titles.join('\n\n'))}">${esc(i.text)}</span>`,
  );
  return html.length ? `<br><b style="color:var(--text)">Sources:</b> ${html.join(' · ')}` : '';
}

const FIT_CLASS = { verified: 't-ok', reported: '', untested: 'fit-untested', fails: 't-bad' };
const unitLabel = (model, id) => model.unitById[id]?.label ?? id;
const gbs = v => (Number.isInteger(v) ? v.toLocaleString() : sig(v));
const usdRange = (lo, hi) => usd(lo) + (hi != null && hi > lo ? `–${usd(hi)}` : '');
const FABRIC = { nvlink: 'NVLink', ethernet: 'Ethernet (RoCE)', pcie: 'PCIe' };

export function renderCandidates(model, state) {
  const tb = el('candTable').querySelector('tbody');
  const { bpw } = bpwOf(state.weights);
  tb.innerHTML = model.CANDIDATES.map(c => {
    const u = model.unitById[c.rig.units[0].unit];
    const n = c.rig.units.reduce((t, x) => t + x.count, 0);
    const ic = c.link;
    const k = ic?.carrier;
    const t = c.rigTotals;
    const price = t.costUsd == null ? DASH : usdRange(t.costUsd, t.costHighUsd);
    const sys = k?.kind === 'system';
    const kName = sys ? 'system' : 'carrier';
    const what = t.bundled ? `${kName}, GPUs included` : k ? `cards + ${kName}${k.parts ? ' + parts' : ''}` : 'cards + bridge/board';
    const priceSub = t.costUsd == null ? 'unpriced' : t.linkPriced === false ? `cards only · ${k ? kName : 'bridge/board'} unpriced` : t.linkPriced ? what : 'cards, street';
    const priceTip = k?.pricing ? `${sys ? 'System' : 'Carrier'}: ${k.pricing.includes} (${k.pricing.asOf}).${k.parts ? ` Parts: ${k.parts.note}` : ''}` : '';
    const ceil = c.models
      .map(id => {
        const m = modelById(id);
        if (!m?.params?.active) return `${esc(m?.label ?? id)}: no parameter count recorded`;
        const draft = draftFor(id, state.spec);
        // A system's own host memory, else the host chosen in the settings.
        const sysGB = k?.host?.memoryGB ?? c.rig.host?.ramGB ?? null;
        const ts = tableSettings(model, state, sysGB ?? state.ram ?? null);
        const table = tablePlan(m, ts);
        // A system's experts run on its own CPUs; a board rig's on the host platform chosen.
        const es = expertSettings(model, state, { host: sys ? { short: 'its CPUs', label: k.host?.cpu, bandwidthGBs: k.host?.bandwidthGBs ?? null } : null, hostGB: sysGB ?? state.ram ?? null });
        const ks = sparseKvSettings(state, { hostGB: sysGB ?? state.ram ?? null });
        const args = { bpw, depth: state.depth, kvK: state.kv, kvV: state.kv, draft: draft?.params ? draft : null, table, experts: es, sparseKv: ks };
        const fl = fit(m, u, { ...args, cards: n, mode: 'tensor' });
        const fll = fit(m, u, { ...args, cards: n, mode: 'layer' });
        const dl = decodeCeiling(m, u, { ...args, cards: n, mode: 'layer' });
        const dt = decodeCeiling(m, u, { ...args, cards: n, mode: 'tensor' });
        const fits = `${fll?.fits ? '<span class="t-ok">fits</span>' : '<span class="t-bad">does not fit</span>'} layer-split${fl && fl.fits !== fll?.fits ? ` · ${fl.fits ? '<span class="t-ok">fits</span>' : '<span class="t-bad">does not fit</span>'} TP` : ''}`;
        const hostWord = sysGB != null ? (sys ? 'the system' : 'the host') : 'a host';
        const cpuNow = fll?.experts?.cpuLayers > 0;
        const host = table ? `<br><span class="sub">${tableLine(table, ts, { hostWord, verdict: !cpuNow && !fll?.sparseKv?.moved })}</span>` : '';
        const kvLine = fll?.sparseKv ? `<br><span class="sub">${sparseKvLine(fll, { hostWord, hostGB: ks.hostGB, verdict: !cpuNow })}</span>` : '';
        const exLine = fll?.experts ? `<br><span class="sub">${expertLine(fll, { hostWord, hostGB: es.hostGB })}${cpuNow ? `, computed by ${hostWords(es.host)}` : ''}</span>` : '';
        const cpuWhy = dl?.cpu?.unknown ? `<br><span class="sub">CPU experts: ${esc(dl.cpu.unknown)}</span>` : '';
        const dr = draft?.params ? `<br><span class="sub">incl. ${fmtGiB(fll?.draft)} ${draft.kind === 'mtp' ? 'MTP head' : 'drafter'}</span>` : draft?.missing ? `<br><span class="sub">${esc(draft.missing)}</span>` : '';
        const ssd = dt?.ssd && !dt.ssd.unknown && (dt.ssd.stall > 0 || dl?.ssd?.stall > 0) ? `<br><span class="sub">SSD stall per token: ${us(dl?.ssd?.stall ?? 0)} layer-split, ${us(dt.ssd.stall)} TP</span>` : dt?.ssd?.unknown ? `<br><span class="sub">SSD cost not modelled: ${esc(dt.ssd.unknown)}</span>` : '';
        return `<b>${esc(m.label)}</b>: ${fits}${dr}${exLine}${kvLine}${host}<br><span class="num">${dl?.tps ? sig(dl.tps) : '—'}</span> layer · <span class="num">${dt?.tps ? sig(dt.tps) : '—'}</span> TP decode${cpuWhy}${ssd}`;
      })
      .join('<br>');
    const fitSubs = (ic?.fits ?? [])
      .map(f => `<span class="sub ${FIT_CLASS[f.status] ?? ''}" title="${esc(f.note ?? '')}">${esc(unitLabel(model, f.unit))}: ${esc(f.status)} ${sys ? 'in this system' : 'on this carrier'}</span>`)
      .join('');
    const peerCell =
      ic?.kind === 'pcie' && ic.pciePath
        ? `<span class="num">PCIe</span><span class="sub">${esc(ic.pciePath)}</span>`
        : `${ic?.peakP2pGBsPerGpu != null ? `<span class="num">${gbs(ic.peakP2pGBsPerGpu)} GB/s</span>` : '<span class="dash" title="The vendor states no GB/s figure">not stated</span>'}<span class="sub">peak P2P per GPU${ic?.linksPerGpu ? ` · ${ic.linksPerGpu} links` : ''}</span>`;
    const kh = k?.host;
    const sysHost = kh && `Built in: ${kh.cpu}${kh.memoryGB ? `, ${n0(kh.memoryGB)} GB host memory` : kh.memoryMaxGB ? `, up to ${n0(kh.memoryMaxGB)} GB host memory` : ''}.`;
    const host = c.rig.host?.note ?? sysHost ?? k?.hostLink?.attach ?? (k ? 'What the host must supply is not recorded for this carrier.' : null);
    const fitNotes = (ic?.fits ?? []).filter(f => f.note).map(f => `${esc(unitLabel(model, f.unit))} here (${esc(f.status)}): ${esc(f.note)}`).join(' ');
    return (
      '<tr class="cand-main">' +
      `<td class="lbl wrap" style="min-width:180px">${esc(c.label)}<span class="sub">${esc(c.status)}</span></td>` +
      `<td class="num">${t.memoryGB ?? '—'} GB</td>` +
      `<td class="num">${u?.memoryBandwidthGBs ?? '—'}<span class="sub">GB/s per card</span></td>` +
      `<td class="num" title="${esc(priceTip)}">${price}<span class="sub">${priceSub}</span></td>` +
      `<td class="lbl wrap" style="min-width:150px;font-size:11.5px">${esc(FABRIC[ic?.kind] ?? ic?.kind ?? 'not recorded')}<span class="sub" title="${esc((k ? k.peer?.note : ic?.note) ?? '')}">${esc(ic?.bridge ?? '')}</span>${fitSubs}</td>` +
      `<td class="lbl wrap" style="min-width:140px;max-width:200px">${peerCell}<span class="sub">${ic?.hostLinkGBs ? `host link ${gbs(ic.hostLinkGBs)} GB/s` : 'host link unverified'}</span></td>` +
      `<td class="lbl wrap" style="font-size:11.5px;color:var(--muted)">${ceil}<span class="sub">at ${fmtDepth(state.depth)} deep, ${esc(WEIGHT_FORMATS[state.weights].label)}, KV ${esc(state.kv)}</span></td>` +
      '</tr>' +
      `<tr class="cand-notes"><td colspan="7">${esc(c.note ?? '')}` +
      `${host ? `<br><b style="color:var(--text)">Host:</b> ${esc(host)}` : ''}` +
      `${k ? `<br><b style="color:var(--text)">${sys ? 'System' : 'Carrier'}:</b> <a href="#carrier-${esc(k.id)}">${esc(k.label)}</a>, shared with every rig on it.${fitNotes ? ` ${fitNotes}` : ''}` : ''}` +
      `${ic?.note ? `<br><b style="color:var(--text)">Interconnect:</b> ${esc(ic.note)}` : ''}` +
      `${sourceLinks([ic?.source, ...(c.sources ?? []), ...(k?.sources ?? [])])}</td></tr>`
    );
  }).join('');
}

/** One carrier or system: the shared cells, then a notes row. A system adds its host and power. */
function carrierRows(model, k) {
  const sys = k.kind === 'system';
  const yes = b => (b ? 'yes' : 'no');
  const pr = k.peer;
  const peer = !pr
    ? '<span class="dash">not recorded</span>'
    : pr.kind === 'none'
      ? 'none<span class="sub">peers meet over PCIe</span>'
      : `${esc(FABRIC[pr.kind] ?? pr.kind)}${pr.wiring ? `<span class="sub">${esc(pr.wiring)}</span>` : ''}<span class="sub">${pr.peakP2pGBsPerGpu != null ? `${gbs(pr.peakP2pGBsPerGpu)} GB/s per GPU` : 'GB/s not stated'}${pr.linksPerGpu ? ` · ${pr.linksPerGpu} links` : ''}</span>`;
  const hl = k.hostLink;
  const sw = k.switch == null ? 'switch not recorded' : k.switch.present ? esc(k.switch.chip ?? 'switch, model not stated') : 'no switch';
  const hostLink = hl
    ? `<span class="num">${gbs(carrierHostGBs(k))} GB/s</span><span class="sub">Gen ${hl.gen} x${hl.lanes}${hl.gpusPerUplink > 1 ? `, shared by ${hl.gpusPerUplink}` : ''}</span>`
    : '<span class="dash">not recorded</span>';
  const bundled = (k.pricing?.modules ?? []).map(m => `${m.count}× ${esc(unitLabel(model, m.unit))}`).join(', ');
  const price = k.pricing
    ? `${usdRange(k.pricing.usd, k.pricing.highUsd)}<span class="sub prose">${esc(k.pricing.includes)} · ${esc(k.pricing.asOf)}</span>${bundled ? `<span class="sub prose">GPUs included: ${bundled}</span>` : ''}${k.parts ? `<span class="sub">+ ${usdRange(k.parts.usd, k.parts.highUsd)} parts</span>` : ''}`
    : `${DASH}<span class="sub">unpriced</span>`;
  const fits = k.fits
    .map(f => `<span class="${FIT_CLASS[f.status] ?? ''}" title="${esc(f.note ?? '')}">${esc(unitLabel(model, f.unit))}</span>: ${esc(f.status)} · ${esc(FABRIC[f.peer] ?? f.peer)}`)
    .join('<br>');
  const h = k.host;
  const hostCell = h
    ? `${esc(h.cpu)}<span class="sub">${h.memoryGB ? `${n0(h.memoryGB)} GB host memory${h.memoryMaxGB && h.memoryMaxGB > h.memoryGB ? `, up to ${n0(h.memoryMaxGB)}` : ''}` : h.memoryMaxGB ? `up to ${n0(h.memoryMaxGB)} GB host memory` : 'host memory not recorded'}</span><span class="sub">${esc(h.chassis)}</span>`
    : '';
  const input = k.power?.input ? `<span class="sub prose">${esc(k.power.input)}</span>` : '';
  const power = k.power?.maxW ? `<span class="num">${n0(k.power.maxW)} W</span>${input}` : `${DASH}<span class="sub">maximum not recorded</span>${input}`;
  const notes = [
    k.note && esc(k.note),
    h?.note && `<b style="color:var(--text)">Host:</b> ${esc(h.note)}`,
    pr?.note && `<b style="color:var(--text)">Peer link:</b> ${esc(pr.note)}`,
    k.switch?.note && `<b style="color:var(--text)">Switch:</b> ${esc(k.switch.note)}`,
    hl && `<b style="color:var(--text)">${sys ? 'Host link' : 'Host'}:</b> ${esc([hl.attach, hl.note].filter(Boolean).join(' '))}`,
    (sys ? k.power?.note : k.power) && `<b style="color:var(--text)">Power:</b> ${esc([sys ? null : k.power.input, k.power.note].filter(Boolean).join('. '))}`,
    k.cooling && `<b style="color:var(--text)">Cooling included:</b> ${yes(k.cooling.included)}${k.cooling.note ? `. ${esc(k.cooling.note)}` : ''}`,
    k.pricing?.note && `<b style="color:var(--text)">Price:</b> ${esc(k.pricing.note)}`,
    k.parts && `<b style="color:var(--text)">Parts:</b> ${esc(k.parts.note)}`,
    ...k.fits.filter(f => f.note).map(f => `<b style="color:var(--text)">${esc(unitLabel(model, f.unit))} (${esc(f.status)}):</b> ${esc(f.note)}`),
  ].filter(Boolean);
  const cols = sys ? 7 : 5;
  return (
    `<tr class="cand-main" id="carrier-${esc(k.id)}">` +
    `<td class="lbl wrap" style="min-width:180px">${esc(k.label)}<span class="sub">${esc([k.maker, `${k.socket} × ${k.slots}`].filter(Boolean).join(' · '))}</span></td>` +
    (sys ? `<td class="lbl wrap" style="font-size:11.5px;min-width:170px">${hostCell}</td>` : '') +
    `<td class="lbl wrap" style="font-size:11.5px;min-width:130px">${peer}</td>` +
    `<td class="lbl wrap" style="font-size:11.5px;min-width:150px">${hostLink}<span class="sub">${sw}</span></td>` +
    (sys ? `<td class="num wrap" style="min-width:110px;max-width:170px">${power}</td>` : '') +
    `<td class="num wrap" style="min-width:${sys ? 100 : 150}px;max-width:230px">${price}</td>` +
    `<td class="lbl wrap" style="font-size:11.5px;min-width:${sys ? 180 : 210}px">${fits}</td>` +
    '</tr>' +
    `<tr class="cand-notes"><td colspan="${cols}">${notes.join('<br>')}${sourceLinks([h?.source, k.power?.source, pr?.source, hl?.source, ...k.fits.map(f => f.source), ...(k.sources ?? [])])}</td></tr>`
  );
}

/** The carrier catalog: one row per board, with what fits in it and how. */
export function renderCarriers(model) {
  const tb = el('carrierTable')?.querySelector('tbody');
  if (tb) tb.innerHTML = model.CARRIERS.filter(k => k.kind !== 'system').map(k => carrierRows(model, k)).join('');
}

/** Whole systems: a board with its own host, chassis and power. */
export function renderSystems(model) {
  const tb = el('systemTable')?.querySelector('tbody');
  if (tb) tb.innerHTML = model.CARRIERS.filter(k => k.kind === 'system').map(k => carrierRows(model, k)).join('');
}

/**
 * Capacity lines for the frontier chart: one per distinct rig memory size, at
 * the parameter count whose weights fill it at the selected bits per weight.
 * Weights only: the cache, activations and runtime overhead come on top.
 */
export function rigCapacityLines(model, bpw) {
  const bySize = new Map();
  for (const c of model.CANDIDATES) {
    const gb = c.rigTotals.memoryGB;
    if (!gb) continue;
    bySize.set(gb, [...(bySize.get(gb) ?? []), c]);
  }
  return [...bySize.entries()].map(([gb, rigs]) => ({
    gb,
    rigs,
    x: (gb * 8) / bpw,
    label: `${gb} GB${rigs.length > 1 ? ` · ${rigs.length} rigs` : ''}`,
  }));
}

const fmtParams = n => (n == null ? '—' : n >= 1e12 ? `${(n / 1e12).toFixed(2).replace(/\.?0+$/, '')}T` : `${Math.round(n / 1e9)}B`);

export function renderFrontierTable(model, state, qi = model.QI) {
  const tb = el('frontierTable')?.querySelector('tbody');
  if (!tb) return;
  const { bpw } = bpwOf(state.weights);
  const rigs = model.CANDIDATES.filter(c => c.rigTotals.memoryGB).sort((a, b) => a.rigTotals.memoryGB - b.rigTotals.memoryGB);
  const frontier = model.FRONTIERS[qi.id] ?? [];
  const withMtp = state.spec === 'mtp';
  const ts = tableSettings(model, state);
  const es = expertSettings(model, state);
  const shown = { now: p => p.onFrontier, ever: p => p.onFrontier || !p.neverOn }[state.frows] ?? (() => true);
  tb.innerHTML = frontier
    .filter(shown)
    .sort((a, b) => b.best.value - a.best.value)
    .map(p => {
      // GPU memory: weights less lookup tables, plus the MTP head when it is counted.
      // Added back only when it is known whether the published total already holds it.
      const draft = withMtp && p.mtp && p.params.mtpInTotal != null ? p.mtp : 0;
      // Lookup tables at the chosen precision (never above what ships), wherever the settings put them.
      const tBits = p.lookupBits == null ? null : ts.bits != null && ts.bits < p.lookupBits ? ts.bits : p.lookupBits;
      const tableGB = p.lookup && tBits != null ? (p.lookup * tBits) / 8 / 1e9 : null;
      const onGpu = ts.place === 'gpu' && tableGB != null ? tableGB : 0;
      // Routed experts in host RAM come off the GPU side; with overflow the rig's
      // spare memory takes back what it can (weights only, as everywhere here).
      // The GPU side is then what the headers hold outside the routed experts.
      const moved = es.place !== 'gpu' && p.routed != null && p.nonRouted != null;
      const routedGB = moved ? (p.routed * bpw) / 8 / 1e9 : 0;
      const gb = (((moved ? p.nonRouted : p.gpu) + draft) * bpw) / 8 / 1e9 + onGpu;
      const fits = rigs.find(c => c.rigTotals.memoryGB >= gb);
      const spare = moved && es.place === 'overflow' && fits ? Math.max(0, fits.rigTotals.memoryGB - gb) : 0;
      const hostExperts = moved ? Math.max(0, routedGB - spare) : 0;
      const rigHost = fits && (fits.link?.carrier?.host?.memoryGB ?? fits.rig.host?.ramGB ?? null);
      const hostGB = rigHost ?? state.ram ?? null;
      const where = { gpu: 'in GPU memory', ram: 'in host RAM', ssd: 'on the SSD' }[ts.place];
      const how = tBits != null && tBits < p.lookupBits ? `at ${tBits} bits` : 'as shipped';
      const lookupSub = !p.lookup
        ? ''
        : tableGB != null
          ? `<span class="sub">${onGpu ? 'incl.' : '+'} ${Math.round(tableGB).toLocaleString()} GB of lookup tables (${fmtParams(p.lookup)}) ${how}, ${where}</span>`
          : `<span class="sub">+ ${fmtParams(p.lookup)} of lookup tables, precision not recorded${ts.place === 'gpu' ? ', not counted here' : ''}</span>`;
      const expertSub = es.place === 'gpu'
        ? ''
        : !moved
          ? p.active && p.active < p.total ? '<span class="sub">routed experts not recorded: counted on the GPUs</span>' : ''
          : `<span class="sub">+ ${Math.round(hostExperts).toLocaleString()} GB of routed experts (${fmtParams(p.routed)}) in host RAM${spare && hostExperts ? `, after the rig takes back ${Math.round(Math.min(spare, routedGB)).toLocaleString()} GB` : !hostExperts ? ': the rig holds them all' : ''}</span>`;
      const mtpSub = !withMtp
        ? ''
        : `<span class="sub">${draft ? `incl. ${fmtParams(p.mtp)} MTP head` : p.mtp ? `${fmtParams(p.mtp)} MTP head; whether the total includes it is not known` : p.mtp === 0 ? 'no MTP head in the checkpoint' : 'MTP head not counted'}</span>`;
      // The host holds the CPU's experts and any tables in host RAM, plus the 8 GiB reserve.
      const ramTables = p.lookup && ts.place === 'ram';
      const hostParts = [hostExperts > 0 ? 'experts' : null, ramTables ? 'tables' : null].filter(Boolean);
      const need = ramTables && tableGB == null ? null : hostExperts + (ramTables ? tableGB : 0) + HOST_RESERVE_BYTES / 1e9;
      const whatHost = hostParts.join(' and ');
      const hostCheck = !fits || !hostParts.length
        ? fits && p.lookup && ts.place === 'ssd' ? '<span class="sub">tables on the SSD</span>' : ''
        : need != null && hostGB != null
          ? `<span class="sub ${need <= (hostGB * 2 ** 30) / 1e9 ? 't-ok' : 'fit-untested'}">${rigHost != null ? 'its' : 'a'} ${hostGB.toLocaleString()} GB host ${need <= (hostGB * 2 ** 30) / 1e9 ? 'holds' : 'is smaller than'} the ${whatHost}</span>`
          : `<span class="sub">plus a host with ${need != null ? `${Math.ceil(need).toLocaleString()} GB` : 'room'} for the ${whatHost}</span>`;
      const now = p.beatenBy && p.beatenBy !== p.knockedOffBy ? `; now also ${esc(p.beatenBy.label)}` : '';
      const status = p.onFrontier
        ? '<span class="t-ok">on the frontier</span>'
        : p.neverOn
          ? `<span class="fit-untested">never on it</span><span class="sub">beaten by ${esc(p.knockedOffBy?.label ?? '?')}${now}</span>`
          : `left ${esc(p.leftOn ?? '?')}<span class="sub">beaten by ${esc(p.knockedOffBy?.label ?? '?')}${now}</span>`;
      return (
        '<tr>' +
        `<td class="lbl wrap" style="min-width:150px">${p.repo ? `<a href="${esc(p.repo.split(' ')[0])}" rel="noopener noreferrer">${esc(p.label)}</a>` : esc(p.label)}<span class="sub">${esc(p.creator)} · ${esc(p.released)}</span></td>` +
        `<td class="num">${fmtParams(p.total)}<span class="sub">${p.active && p.active !== p.total ? `${fmtParams(p.active)} active` : p.active ? 'dense' : 'active not stated'}</span></td>` +
        `<td class="lbl wrap" style="min-width:120px;max-width:170px;font-size:11.5px">${esc(p.weights?.precision ?? 'not recorded')}${p.weights?.sizeGB ? `<span class="sub">${p.weights.sizeGB.toLocaleString()} GB download</span>` : ''}</td>` +
        `<td class="num">${p.best.value}<span class="sub" title="${esc(p.best.variant)}">${esc(p.best.variant.length > 22 ? `${p.best.variant.slice(0, 21)}…` : p.best.variant)}</span></td>` +
        `<td class="num">${Math.round(gb).toLocaleString()} GB<span class="sub">${p.lookup || moved ? 'on the GPUs, ' : ''}weights at ${bpw} bpw</span>${mtpSub}${expertSub}${lookupSub}</td>` +
        `<td class="lbl wrap" style="min-width:130px;max-width:190px;font-size:11.5px">${fits ? `${esc(fits.label)}<span class="sub">${fits.rigTotals.memoryGB} GB, weights only</span>${hostCheck}` : '<span class="t-bad">no rig here</span><span class="sub">offload or more cards</span>'}</td>` +
        `<td class="lbl wrap" style="min-width:150px;max-width:200px;font-size:11.5px">${status}</td>` +
        '</tr>'
      );
    })
    .join('');
  const cap = el('frontierCap');
  if (cap && qi) {
    const unscored = model.raw.openModels.length - frontier.length;
    cap.innerHTML = `${frontier.filter(p => p.onFrontier).length} of ${frontier.length} open models on the frontier${unscored ? ` (${unscored} more have no score on it)` : ''} · scores: <a href="${esc(qi.url)}" rel="noopener noreferrer">${esc(qi.label)}</a> v${qi.version}, as of ${esc(qi.asOf)}${qi.scale?.kind === 'anchored' ? ` · a fitted scale (${qi.scale.anchors.map(a => `${esc(a.variant)} = ${a.value}`).join(', ')}): differences mean something, ratios do not` : ''} · dashed lines: rig memory filled by weights at ${bpw} bpw · a whisker runs from a model's total back to what has to sit on the GPUs when its lookup tables stay off them${withMtp ? ' · MTP heads counted where the checkpoint was read and it is known whether the published total includes them; drafters are not counted here' : ''}`;
  }
  const note = el('frontierNote');
  if (note && qi) note.innerHTML = `<b>${esc(qi.attribution)}</b>${qi.note ? ` ${esc(qi.note)}` : ''}`;
}

export { KV_BYTES_PER_ELEMENT };
