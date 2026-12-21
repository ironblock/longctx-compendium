// Entry point: loads the data, owns the view state (mirrored into the page
// address so any view can be shared as a link), and wires the controls.
// Everything it renders is a pure function of (model, state).

import { load, FORMATS } from './data.js';
import { MODELS } from './models.js';
import {
  WEIGHT_FORMATS,
  WEIGHT_CHOICES,
  KV_CHOICES,
  SPEC_CHOICES,
  TABLE_PLACES,
  EXPERT_PLACES,
  SPARSE_KV_PLACES,
  hasSparseLayers,
  TABLE_BITS,
  HOST_RAM_CHOICES,
  TURN_IN_CHOICES,
  TURN_OUT_CHOICES,
  CARD_STEPS,
  attentionLayout,
  LAYOUT_LABEL,
  decodeBytesPerStep,
  kvBytesAt,
  kvBytesPerToken,
  recurrentStateBytes,
  routedReadParams,
  bpwOf,
  fmtGiB,
} from './ceiling.js';
import { renderScatter, renderDepth, renderFrontier, resizeCharts, LAYOUT_COLOR, vendorColor } from './charts.js';
import { rangeSlider, slider } from './sliders.js';
import {
  unitMatch,
  renderHardwareTable,
  renderCeilingTable,
  renderObservations,
  openModelLabel,
  renderCandidates,
  renderCarriers,
  renderSystems,
  renderFrontierTable,
  driveFigures,
  hostFigures,
  rigCapacityLines,
  fmtDepth,
  esc,
} from './tables.js';

const el = id => document.getElementById(id);

const FMT_LABEL = { tf32: 'TF32', bf16: 'BF16', fp16: 'FP16', fp8: 'FP8', fp6: 'FP6', fp4: 'FP4', int8: 'INT8', int4: 'INT4' };
const SCATTER_PRECS = ['fp16', 'bf16', 'fp8', 'int8', 'fp4'];
const SORT_KEYS = ['label', 'mem', 'bw', 'prec', 'host', 'link', 'tdp', 'street', 'perGB', 'bwPerK'];

/** The "Not recorded" choice in the observation model filter. */
export const NO_MODEL = '__none';

/** A section link (#ceilings) is an anchor, not a view; only key=value fragments carry state. */
const isStateHash = h => h.includes('=');
/** The page's tabs, in order; the first is the default view. */
const TABS = ['hardware', 'ceilings', 'observations', 'rigs', 'frontier', 'method'];
/** Tabs whose numbers follow the shared weights, cache and depth settings. */
const SETTINGS_TABS = new Set(['ceilings', 'rigs', 'frontier']);
/** The chart precision a view gets when the address does not name one. */
const inferredPrec = fmt => [...fmt].find(f => SCATTER_PRECS.includes(f)) ?? 'fp16';

const DEFAULTS = {
  fmt: [],
  fmtUnknownOk: false,
  bwMin: null,
  bwMax: null,
  memMin: null,
  memMax: null,
  priceMin: null,
  priceMax: null,
  linkMin: null,
  linkMax: null,
  hostMin: null,
  hostMax: null,
  formsOff: [],
  vendorsOff: [],
  scatterPrec: 'fp16',
  hwSort: 'bw:desc',
  // The ceilings table: by decode ceiling, or by expected turns an hour per $1k.
  ceilSort: 'decode',
  model: 'qwen38_27b',
  weights: 'q4_k_m',
  kv: 'f16',
  spec: 'off',
  // Lookup tables: where they sit, at what precision, the host RAM to check them
  // against (null: not chosen) and the drive read when they sit on an SSD (null: the first listed).
  tables: 'ram',
  tbits: 'shipped',
  ram: null,
  ssd: null,
  // Routed experts: GPU memory, or host RAM for the CPU; the host platform whose
  // memory bandwidth the CPU reads at (null: the first listed).
  experts: 'gpu',
  plat: null,
  // A block-sparse layer's keys and values: in GPU memory, or in host RAM with a GPU cache.
  skv: 'gpu',
  depth: 131072,
  // A turn: the tokens a message adds to a cached conversation, and those written back.
  turnIn: 4096,
  turnOut: 1536,
  cards: 'auto',
  // Context depth runs from 1K to 256K tokens, on a log scale, in 1K steps.
  depthMin: 1024,
  depthMax: 262144,
  split: 'tensor',
  scope: 'filtered',
  obsDevice: '',
  obsModel: '',
  obsMetric: 'all',
  obsProv: 'all',
  obsSpec: 'all',
  // The frontier's quality index: null draws the data's default.
  qi: null,
  // The frontier table's rows: on the frontier now, on it when released (which
  // includes now), or every scored model.
  frows: 'ever',
  tab: 'hardware',
};

// --- state <-> address --------------------------------------------------------

function readState() {
  const raw = location.hash.slice(1);
  const q = new URLSearchParams(isStateHash(raw) ? raw : '');
  const num = k => (q.has(k) && q.get(k) !== '' && Number.isFinite(Number(q.get(k))) ? Number(q.get(k)) : DEFAULTS[k]);
  const str = (k, allowed) => (q.has(k) && (!allowed || allowed.includes(q.get(k))) ? q.get(k) : DEFAULTS[k]);
  const list = k => (q.get(k) ? q.get(k).split(',').filter(Boolean) : DEFAULTS[k]);
  const [sk, sd] = str('sort').split(':');
  // A range typed backwards in an address is read the right way round.
  const span = (a, b) => (a != null && b != null && a > b ? [b, a] : [a, b]);
  const [bwMin, bwMax] = span(num('bw'), num('bwmax'));
  const [memMin, memMax] = span(num('mem'), num('memmax'));
  const [priceMin, priceMax] = span(num('pricemin'), num('price'));
  const [linkMin, linkMax] = span(num('link'), num('linkmax'));
  const [hostMin, hostMax] = span(num('host'), num('hostmax'));
  const d = q.has('d') && q.get('d') !== '' && Number.isFinite(Number(q.get('d'))) ? Number(q.get('d')) : DEFAULTS.depth;
  return {
    fmt: new Set(list('fmt').filter(f => FORMATS.includes(f))),
    fmtUnknownOk: q.get('unk') === '1',
    // Filters are [min, max] with null for an open end. "bw" and "price" keep
    // the meanings they had as single thresholds, so older links still work.
    bwMin,
    bwMax,
    memMin,
    memMax,
    priceMin,
    priceMax,
    linkMin,
    linkMax,
    hostMin,
    hostMax,
    formsOff: new Set(list('ffoff')),
    vendorsOff: new Set(list('voff')),
    // With no chart precision in the address, the chart follows the first format asked for.
    scatterPrec: q.has('prec') ? str('prec', SCATTER_PRECS) : inferredPrec(list('fmt')),
    hwSort: SORT_KEYS.includes(sk) ? { key: sk, dir: sd === 'asc' ? 'asc' : 'desc' } : { key: 'bw', dir: 'desc' },
    ceilSort: str('csort', ['decode', 'value']),
    model: str('model', Object.keys(MODELS)),
    weights: str('w', WEIGHT_CHOICES),
    kv: str('kv', KV_CHOICES.map(k => k.id)),
    spec: str('spec', SPEC_CHOICES.map(k => k.id)),
    tables: str('tbl', TABLE_PLACES.map(k => k.id)),
    tbits: str('tbits', TABLE_BITS.map(k => k.id)),
    ram: HOST_RAM_CHOICES.includes(num('ram')) ? num('ram') : null,
    // Checked against the drives once the data has loaded.
    ssd: q.get('ssd') || null,
    experts: str('ex', EXPERT_PLACES.map(k => k.id)),
    skv: str('skv', SPARSE_KV_PLACES.map(k => k.id)),
    // Checked against the host platforms once the data has loaded.
    plat: q.get('plat') || null,
    depth: Math.min(DEFAULTS.depthMax, Math.max(DEFAULTS.depthMin, Math.round(d / 1024) * 1024)),
    turnIn: TURN_IN_CHOICES.includes(num('tin')) ? num('tin') : DEFAULTS.turnIn,
    turnOut: TURN_OUT_CHOICES.includes(num('tout')) ? num('tout') : DEFAULTS.turnOut,
    cards: str('n', ['auto', '1', '2', '3', '4', '5', '6', '7', '8']),
    split: str('split', ['tensor', 'layer']),
    scope: str('scope', ['filtered', 'all']),
    obsDevice: str('od'),
    obsModel: str('om'),
    obsMetric: str('omet', ['all', 'decode', 'prefill', 'ttft']),
    obsProv: str('oprov', ['all', 'witnessed', 'reported']),
    obsSpec: str('ospec', ['all', 'on', 'off']),
    // Checked against the declared indexes once the data has loaded.
    qi: q.get('qi') || null,
    frows: str('frows', ['now', 'ever', 'all']),
    tab: str('tab', TABS),
  };
}
// The keys DEFAULTS uses under their address names.
Object.assign(DEFAULTS, { ex: DEFAULTS.experts, tbl: DEFAULTS.tables, ram: null, link: null, linkmax: null, host: null, hostmax: null, ffoff: DEFAULTS.formsOff, bw: null, bwmax: null, mem: null, memmax: null, pricemin: null, price: null, sort: DEFAULTS.hwSort, csort: DEFAULTS.ceilSort, voff: DEFAULTS.vendorsOff, prec: DEFAULTS.scatterPrec, w: DEFAULTS.weights, d: DEFAULTS.depth, tin: DEFAULTS.turnIn, tout: DEFAULTS.turnOut, n: DEFAULTS.cards, od: '', om: '', omet: 'all', oprov: 'all', ospec: 'all' });

function writeState(s) {
  const q = new URLSearchParams();
  const put = (k, v, def) => {
    if (v != null && v !== '' && String(v) !== String(def)) q.set(k, v);
  };
  put('fmt', [...s.fmt].join(','), '');
  if (s.fmtUnknownOk) q.set('unk', '1');
  put('bw', s.bwMin, null);
  put('bwmax', s.bwMax, null);
  put('mem', s.memMin, null);
  put('memmax', s.memMax, null);
  put('pricemin', s.priceMin, null);
  put('price', s.priceMax, null);
  put('link', s.linkMin, null);
  put('linkmax', s.linkMax, null);
  put('host', s.hostMin, null);
  put('hostmax', s.hostMax, null);
  put('ffoff', [...s.formsOff].join(','), '');
  put('voff', [...s.vendorsOff].join(','), '');
  put('prec', s.scatterPrec, inferredPrec(s.fmt));
  put('sort', `${s.hwSort.key}:${s.hwSort.dir}`, DEFAULTS.hwSort);
  put('csort', s.ceilSort, DEFAULTS.ceilSort);
  put('model', s.model, DEFAULTS.model);
  put('w', s.weights, DEFAULTS.weights);
  put('kv', s.kv, DEFAULTS.kv);
  put('spec', s.spec, DEFAULTS.spec);
  put('tbl', s.tables, DEFAULTS.tables);
  put('tbits', s.tbits, DEFAULTS.tbits);
  put('ram', s.ram, null);
  put('ssd', s.ssd, null);
  put('ex', s.experts, DEFAULTS.experts);
  put('skv', s.skv, DEFAULTS.skv);
  put('plat', s.plat, null);
  put('d', s.depth, DEFAULTS.depth);
  put('tin', s.turnIn, DEFAULTS.turnIn);
  put('tout', s.turnOut, DEFAULTS.turnOut);
  put('n', s.cards, DEFAULTS.cards);
  put('split', s.split, DEFAULTS.split);
  put('scope', s.scope, DEFAULTS.scope);
  put('od', s.obsDevice, '');
  put('om', s.obsModel, '');
  put('omet', s.obsMetric, 'all');
  put('oprov', s.obsProv, 'all');
  put('ospec', s.obsSpec, 'all');
  put('qi', s.qi, null);
  put('frows', s.frows, DEFAULTS.frows);
  put('tab', s.tab, DEFAULTS.tab);
  const hash = q.toString();
  // A default view leaves a section anchor alone.
  if (!hash && location.hash && !isStateHash(location.hash.slice(1))) return;
  history.replaceState(null, '', hash ? `#${hash}` : location.pathname + location.search);
}

// --- controls -------------------------------------------------------------------

/** A row of chip buttons. `isOn(v)` decides the pressed state; `onPick(v)` handles a press. */
function chips(id, items, isOn, onPick, cls = () => '') {
  const host = el(id);
  // Rebuilding the row would drop keyboard focus to the page; put it back.
  const focused = host.contains(document.activeElement) ? document.activeElement.dataset.i : null;
  host.innerHTML = items
    .map((it, i) => `<button type="button" data-i="${i}" class="${isOn(it.v) ? 'on' : ''} ${cls(it.v)}" aria-pressed="${isOn(it.v)}"${it.title ? ` title="${esc(it.title)}"` : ''}>${it.dot ? `<span class="vdot" style="--c:${esc(it.dot)}" aria-hidden="true"></span>` : ''}${esc(it.label)}</button>`)
    .join('');
  if (focused != null) host.querySelector(`[data-i="${focused}"]`)?.focus();
  host.onclick = e => {
    const b = e.target.closest('button');
    if (b) onPick(items[Number(b.dataset.i)].v);
  };
}

function fail(err) {
  console.error(err);
  const box = el('loadError');
  box.textContent = `Could not render the compendium — ${err.message}`;
  box.classList.remove('hidden');
  document.querySelectorAll('.chartbox, .tscroll').forEach(n => n.classList.add('hidden'));
}

const usd = v => `$${Math.round(v).toLocaleString()}`;
const gbs = v => `${(Math.round(v * 10) / 10).toLocaleString()} GB/s`;
/** "≥ a", "≤ b" or "a–b" for a filter's [min, max]. */
const spanText = ([a, b], f) => (a != null && b != null ? `${f(a)}–${f(b)}` : a != null ? `≥ ${f(a)}` : `≤ ${f(b)}`);

/** Nice round numbers on a log scale: two significant figures, three above 1,000. */
const roundTo = (v, step) => Math.round(v / step) * step;
const snapBandwidth = v => (v < 1000 ? roundTo(v, 10) : roundTo(v, 50));
const snapMemory = v => (v < 64 ? Math.round(v) : roundTo(v, 4));
const snapPrice = v => (v < 2000 ? roundTo(v, 50) : v < 20000 ? roundTo(v, 250) : roundTo(v, 1000));
const snapDepth = v => Math.max(1024, Math.round(v / 1024) * 1024);
/** Round a catalog extent outward to 1, 2 or 5 times a power of ten. */
function niceBound(v, up) {
  const p = 10 ** Math.floor(Math.log10(v));
  const steps = [1, 2, 5, 10];
  const f = v / p;
  return (up ? steps.find(x => x >= f - 1e-9) : steps.slice().reverse().find(x => x <= f + 1e-9)) * p;
}

try {
  const model = await load();
  const state = readState();
  // An address naming a drive this data does not list falls back to the first one.
  const checkDrive = () => {
    if (state.ssd && !model.driveById[state.ssd]) state.ssd = null;
    if (state.plat && !model.hostById[state.plat]) state.plat = null;
    if (state.qi && !model.QIS.some(q => q.id === state.qi)) state.qi = null;
  };
  checkDrive();

  const vendors = [...new Set(model.UNITS.map(u => u.vendor ?? 'Other'))];
  const FORM_ORDER = ['PCIe', 'SXM', 'OAM', 'MPX', 'integrated', 'other', 'not recorded'];
  const FORM_TITLE = {
    PCIe: 'Add-in cards. Click to hide or show',
    SXM: "NVIDIA's SXM modules (SXM2 to SXM6), which need a vendor baseboard. Click to hide or show",
    OAM: 'OCP Accelerator Modules, which need a baseboard. Click to hide or show',
    MPX: "Apple's MPX modules, which fit only the Mac Pro (2019). Click to hide or show",
    integrated: 'A GPU inside an SoC or APU, with no PCIe link of its own. Click to hide or show',
  };
  const forms = FORM_ORDER.filter(f => model.UNITS.some(u => (u.form ?? 'not recorded') === f));

  const matchesNow = () => new Map(model.UNITS.map(u => [u.id, unitMatch(u, state)]));

  // ---- 1. Hardware
  function renderHardware() {
    chips('fmtChips', FORMATS.map(f => ({ v: f, label: FMT_LABEL[f] })), v => state.fmt.has(v), v => {
      state.fmt.has(v) ? state.fmt.delete(v) : state.fmt.add(v);
      // The chart follows the first format asked for, when it can show it.
      const first = [...state.fmt].find(f => SCATTER_PRECS.includes(f));
      if (first) state.scatterPrec = first;
      update('hw');
    });
    el('fmtUnknownOk').checked = state.fmtUnknownOk;
    sliders.bw.set([state.bwMin, state.bwMax]);
    sliders.mem.set([state.memMin, state.memMax]);
    sliders.price.set([state.priceMin, state.priceMax]);
    sliders.link.set([state.linkMin, state.linkMax]);
    sliders.host.set([state.hostMin, state.hostMax]);
    chips(
      'formChips',
      forms.map(f => ({ v: f, label: f === 'integrated' ? 'Integrated' : f, title: FORM_TITLE[f] ?? 'Click to hide or show' })),
      v => !state.formsOff.has(v),
      v => {
        state.formsOff.has(v) ? state.formsOff.delete(v) : state.formsOff.add(v);
        update('hw');
      },
      v => (state.formsOff.has(v) ? 'off' : '')
    );
    chips(
      'vendorChips',
      vendors.map(v => ({ v, label: v, title: 'Click to hide or show', dot: vendorColor(v) })),
      v => !state.vendorsOff.has(v),
      v => {
        state.vendorsOff.has(v) ? state.vendorsOff.delete(v) : state.vendorsOff.add(v);
        update('hw');
      },
      v => (state.vendorsOff.has(v) ? 'off' : '')
    );
    chips('scatterPrecChips', SCATTER_PRECS.map(p => ({ v: p, label: FMT_LABEL[p] })), v => state.scatterPrec === v, v => {
      state.scatterPrec = v;
      update('hw');
    });

    const matches = matchesNow();
    const ok = model.UNITS.filter(u => matches.get(u.id).ok);
    const almost = model.UNITS.filter(u => {
      const m = matches.get(u.id);
      return !m.ok && !state.fmtUnknownOk && m.onlyUnknown && unitMatch(u, { ...state, fmtUnknownOk: true }).ok;
    });
    const parts = [];
    if (state.fmt.size) parts.push(`${[...state.fmt].map(f => FMT_LABEL[f]).join(' + ')} matrix support`);
    if (state.bwMin != null || state.bwMax != null) {
      // 1 TiB/s is the one bandwidth people ask for by name.
      const tib = state.bwMin != null && Math.abs(state.bwMin - 1099.511627776) < 0.05 ? ' (1 TiB/s)' : '';
      parts.push(`bandwidth ${spanText([state.bwMin, state.bwMax], gbs)}${tib}`);
    }
    if (state.memMin != null || state.memMax != null) parts.push(`${spanText([state.memMin, state.memMax], v => `${v} GB`)} per card`);
    if (state.priceMin != null || state.priceMax != null) parts.push(`street price ${spanText([state.priceMin, state.priceMax], usd)} (unpriced units drop out)`);
    if (state.linkMin != null || state.linkMax != null) parts.push(`${spanText([state.linkMin, state.linkMax], n => `${n}`)} cards joined without PCIe`);
    if (state.hostMin != null || state.hostMax != null) parts.push(`PCIe host link ${spanText([state.hostMin, state.hostMax], v => `${v} GB/s`)} each way (integrated GPUs drop out)`);
    if (state.formsOff.size) parts.push(`hiding ${[...state.formsOff].join(', ')}`);
    if (state.vendorsOff.size) parts.push(`hiding ${[...state.vendorsOff].join(', ')}`);
    // Cards out only because nobody has sourced their link yet.
    const linkUnknown = model.UNITS.filter(u => matches.get(u.id).linkUnknown && unitMatch(u, { ...state, linkMin: null, linkMax: null }).ok);
    el('hwSummary').innerHTML =
      `<b>${ok.length}</b> of ${model.UNITS.length} units match${parts.length ? `: ${esc(parts.join(' · '))}` : ' (no filter set)'}.` +
      (almost.length
        ? ` ${almost.length} more would if their unsourced support were confirmed: ${almost.map(u => esc(u.label)).join(', ')}.`
        : '') +
      (linkUnknown.length ? ` ${linkUnknown.length} more ${linkUnknown.length > 1 ? 'have' : 'has'} no sourced link figure yet: ${linkUnknown.map(u => esc(u.label)).join(', ')}.` : '');
    el('hwReset').hidden = !parts.length;

    const sc = renderScatter(model.UNITS, new Set(ok.map(u => u.id)), state.scatterPrec);
    el('scatterCap').textContent = `bandwidth vs dense ${FMT_LABEL[state.scatterPrec]} throughput · ${sc.plotted} of ${model.UNITS.length} units have both figures · ${sc.on} plotted match${sc.vector ? ` · ${sc.vector} at a vector rate (no matrix units)` : ''}${sc.unofficial ? ` · ${sc.unofficial} of the figures are unofficial (hover a point)` : ''}`;
    // The legend names each vendor's colour, then says what solid and faint mean.
    el('scatterLegend').innerHTML =
      vendors.map(v => `<span><span class="swatch" style="background:${esc(vendorColor(v))}"></span>${esc(v)}</span>`).join('') +
      `<span>solid and labelled: matches the filters</span>` +
      `<span><span class="swatch ring"></span>ring: vector rate, no matrix units</span>` +
      `<span><span class="swatch faint" style="background:var(--muted)"></span>faint: filtered out — hover to name it</span>`;
    renderHardwareTable(model, state, matches);
    return ok;
  }

  // ---- 2. Ceilings
  const modelIds = Object.keys(MODELS).filter(id => MODELS[id].params?.active);

  // A small cache (Inkling 2 Mini: 32 MiB per 1K tokens) reads as 0.0 GiB, so it is given in MiB.
  const perThousand = b => (b == null ? '—' : b < 0.1 * 2 ** 30 ? `${Math.round(b / 2 ** 20)} MiB` : fmtGiB(b));

  function renderModelCard() {
    const m = MODELS[state.model];
    const t = m.layerTypes;
    const layout = attentionLayout(m);
    const layers = [
      t.full_attention ? `${t.full_attention} full-attention` : '',
      t.sliding_attention ? `${t.sliding_attention} sliding-window (${m.slidingWindow.toLocaleString()})` : '',
      t.linear_attention ? `${t.linear_attention} linear-attention` : '',
    ].filter(Boolean).join(' + ');
    const { bpw } = bpwOf(state.weights);
    const depths = [4096, 32768, 131072, 262144].filter(d => !m.maxPositions || d <= m.maxPositions * 1.01);
    const rows = depths
      .map(d => {
        const b = decodeBytesPerStep(m, { bpw, depth: d, kvK: state.kv, kvV: state.kv });
        if (!b) return '';
        const share = (100 * (b.kv + b.state)) / b.total;
        return `<tr><td class="lbl">${fmtDepth(d)}</td><td class="num">${fmtGiB(b.weights)}</td><td class="num">${fmtGiB(b.kv + b.state)}</td><td class="num">${share.toFixed(0)}%</td></tr>`;
      })
      .join('');
    const moe = m.moe ? `MoE: ${m.moe.experts} experts, ${m.moe.expertsPerToken} routed per token${m.moe.shared ? ` + ${m.moe.shared} shared` : ''}` : 'dense: every weight read per token';
    // What can move to host RAM, and what a token then reads there.
    const routed = m.moe?.routed
      ? `<div title="${esc(m.moe.split ?? '')}">routed experts: ${(m.moe.routed / 1e9).toFixed(1)}B over ${m.moe.layers} layers, ${(routedReadParams(m) / 1e9).toFixed(2)}B read a token: placed by the Routed experts setting</div>`
      : m.moe ? '<div>routed-expert weights not recorded, so they stay in GPU memory</div>' : '';
    el('modelCard').innerHTML =
      `<div><div class="k">Shape</div><div class="big">${esc(m.label)}</div>` +
      `<div>${(m.params.total / 1e9).toFixed(1)}B parameters, ${(m.params.active / 1e9).toFixed(1)}B active · ${esc(moe)}</div>` +
      routed +
      (m.params.mtp != null || m.params.lookup
        ? `<div title="${esc(m.params.split ?? '')}">${[
            m.params.mtp ? `plus a ${(m.params.mtp / 1e9).toFixed(2)}B MTP head, counted only with draft weights on` : m.params.mtp === 0 ? 'no MTP head' : '',
            m.params.lookup ? `a ${(m.params.lookup / 1e9).toFixed(1)}B lookup table (${m.params.lookupBits}-bit as shipped)${m.lookupReads ? `, ${m.lookupReads.tables.map(t => `${t.rows} rows a token at layer ${t.layer}`).join(' and ')}` : ''}: placed by the Lookup tables setting` : '',
          ].filter(Boolean).join(' · ')}</div>`
        : '') +
      `<div style="margin-top:4px">${m.layers} layers: ${esc(layers)}</div>` +
      (m.loop
        ? `<div title="${esc(m.loop.note ?? '')}">layers ${m.loop.start}-${m.loop.end - 1} run ${m.loop.passes} times a token: ${m.layers + (m.loop.passes - 1) * (m.loop.end - m.loop.start)} layer passes, each holding its own cache; ${((m.params.active + (m.loop.passes - 1) * m.loop.active) / 1e9).toFixed(1)}B active with the loop</div>`
        : '') +
      `<div>${m.heads} attention heads, ${m.kvHeads} KV heads × ${m.headDim}</div>` +
      `<div style="margin-top:4px"><a href="${esc(m.source)}">config</a>${m.params.source ? ` · <a href="${esc(m.params.source)}">parameter count</a>` : ''}</div></div>` +
      `<div><div class="k">Attention layout</div><div class="big" style="color:${LAYOUT_COLOR()[layout]}">${esc(LAYOUT_LABEL[layout])}</div>` +
      `<div>KV cache grows ${perThousand(kvBytesPerToken(m, state.kv) * 1024)} per 1K tokens at ${esc(state.kv)}` +
      `${t.sliding_attention ? `, plus a fixed ${fmtGiB(kvBytesAt(m, m.slidingWindow, state.kv) - kvBytesPerToken(m, state.kv) * m.slidingWindow)} for the sliding layers once past their ${m.slidingWindow.toLocaleString()}-token window` : ''}` +
      `${m.sparse ? `; each step reads at most ${m.sparse.budget.toLocaleString()} positions of it${m.sparse.index ? `, after its indexer scans a ${m.sparse.index.headDim}-value key for every ${m.sparse.index.pool} positions (counted in the growth)` : ''}` : ''}` +
      `${recurrentStateBytes(m) ? `; ${fmtGiB(recurrentStateBytes(m))} of fixed recurrent state` : ''}.</div>` +
      (m.note ? `<div style="margin-top:4px">${esc(m.note)}</div>` : '') +
      `</div>` +
      `<div><div class="k">Bytes one decode step reads</div>` +
      `<table><thead><tr><th class="lbl">depth</th><th>weights</th><th>cache + state</th><th>cache share</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  function depthSeries() {
    const { bpw } = bpwOf(state.weights);
    const steps = [];
    for (let d = 1024; d <= 1048576; d *= 2) steps.push(d);
    return modelIds.map(id => {
      const m = MODELS[id];
      const base = decodeBytesPerStep(m, { bpw, depth: 0, kvK: state.kv, kvV: state.kv }).total;
      const max = m.maxPositions ?? 262144;
      return {
        id,
        label: m.label,
        layout: attentionLayout(m),
        points: steps.filter(d => d <= max * 1.01).map(d => ({ x: d, y: (100 * base) / decodeBytesPerStep(m, { bpw, depth: d, kvK: state.kv, kvV: state.kv }).total })),
      };
    });
  }

  function renderCeilControls() {
    const sel = el('modelSelect');
    if (!sel.options.length) {
      const groups = { full: [], sliding: [], linear: [] };
      for (const id of modelIds) groups[attentionLayout(MODELS[id])].push(id);
      sel.innerHTML = Object.entries(groups)
        .filter(([, ids]) => ids.length)
        .map(([k, ids]) => `<optgroup label="${esc(LAYOUT_LABEL[k])}">${ids.map(id => `<option value="${id}">${esc(MODELS[id].label)}</option>`).join('')}</optgroup>`)
        .join('');
      sel.onchange = () => {
        state.model = sel.value;
        update('model');
      };
    }
    sel.value = state.model;
    chips('weightChips', WEIGHT_CHOICES.map(w => ({ v: w, label: WEIGHT_FORMATS[w].label, title: WEIGHT_FORMATS[w].note })), v => state.weights === v, v => {
      state.weights = v;
      update('model');
    });
    chips('kvChips', KV_CHOICES.map(k => ({ v: k.id, label: k.label })), v => state.kv === v, v => {
      state.kv = v;
      update('model');
    });
    chips('specChips', SPEC_CHOICES.map(k => ({ v: k.id, label: k.label, title: k.title })), v => state.spec === v, v => {
      state.spec = v;
      update('model');
    });
    chips('tableChips', TABLE_PLACES.map(k => ({ v: k.id, label: k.label, title: k.title })), v => state.tables === v, v => {
      state.tables = v;
      update('model');
    });
    chips('tableBitsChips', TABLE_BITS.map(k => ({ v: k.id, label: k.label, title: k.title })), v => state.tbits === v, v => {
      state.tbits = v;
      update('model');
    });
    chips('ramChips', HOST_RAM_CHOICES.map(g => ({ v: g, label: g == null ? 'Not chosen' : g >= 1024 ? `${g / 1024} TB` : `${g} GB`, title: g == null ? 'Say what a host needs rather than whether one holds it. Systems use their own memory' : `Check the tables against a host with ${g} GB of RAM, less 8 GiB for the OS and engine. Systems use their own memory` })), v => state.ram === v, v => {
      state.ram = v;
      update('model');
    });
    if (model.DRIVES.length) {
      const first = model.DRIVES[0].id;
      chips('ssdChips', model.DRIVES.map(d => ({ v: d.id, label: d.short ?? d.label, title: `${d.label}, ${d.interface}: ${driveFigures(d)} (measured QD1; peak from the maker), ${d.seqReadMBs.toLocaleString()} MB/s sequential` })), v => (state.ssd ?? first) === v, v => {
        state.ssd = v === first ? null : v;
        update('model');
      });
      const d = model.driveById[state.ssd] ?? model.DRIVES[0];
      el('ssdNote').innerHTML = `<a href="${esc(d.source)}" rel="noopener noreferrer">${esc(d.label)}</a>, ${esc(d.interface)}: <a href="${esc(d.randomRead.measured.url)}" rel="noopener noreferrer">${Math.round(d.randomRead.latencyUs)} µs</a> a 4K read at queue depth 1 (measured), ${driveFigures(d).split(', ')[1]} (maker)`;
    }
    chips('expertChips', EXPERT_PLACES.map(k => ({ v: k.id, label: k.label, title: k.title })), v => state.experts === v, v => {
      state.experts = v;
      update('model');
    });
    chips('sparseKvChips', SPARSE_KV_PLACES.map(k => ({ v: k.id, label: k.label, title: k.title })), v => state.skv === v, v => {
      state.skv = v;
      update('model');
    });
    const sm = MODELS[state.model];
    el('sparseKvNote').textContent = hasSparseLayers(sm)
      ? `${sm.label}: ${sm.layerTypes.full_attention} block-sparse layers, each reading at most ${sm.sparse.budget.toLocaleString()} positions a step`
      : `${sm.label} has no block-sparse layers: no effect on it`;
    if (model.HOSTS.length) {
      const first = model.HOSTS[0].id;
      chips('platChips', model.HOSTS.map(h => ({ v: h.id, label: h.short ?? h.label, title: `${h.label}: ${hostFigures(h)}. Systems use their own CPUs` })), v => (state.plat ?? first) === v, v => {
        state.plat = v === first ? null : v;
        update('model');
      });
      const h = model.hostById[state.plat] ?? model.HOSTS[0];
      el('platNote').innerHTML = `<a href="${esc(h.source)}" rel="noopener noreferrer">${esc(h.label)}</a>: ${esc(hostFigures(h))}${h.measured ? `; <a href="${esc(h.measured.url)}" rel="noopener noreferrer">${Math.round(h.measured.GBs)} GB/s measured</a>` : ''}`;
    }
    const tok = n => (n >= 1024 ? `${n / 1024}K` : String(n));
    chips('turnInChips', TURN_IN_CHOICES.map(n => ({ v: n, label: tok(n), title: `A message that adds ${n.toLocaleString()} tokens to the cached conversation` })), v => state.turnIn === v, v => {
      state.turnIn = v;
      update('model');
    });
    chips('turnOutChips', TURN_OUT_CHOICES.map(n => ({ v: n, label: tok(n), title: `A reply of ${n.toLocaleString()} tokens, reasoning included` })), v => state.turnOut === v, v => {
      state.turnOut = v;
      update('model');
    });
    sliders.depth.set(state.depth);
    el('cardsAuto').checked = state.cards === 'auto';
    sliders.cards.set(state.cards === 'auto' ? lastCards : Number(state.cards), state.cards === 'auto');
    chips('splitChips', [{ v: 'tensor', label: 'Tensor parallel' }, { v: 'layer', label: 'Layer split' }], v => state.split === v, v => {
      state.split = v;
      update('calc');
    });
    chips('scopeChips', [{ v: 'filtered', label: 'Matching the hardware filters' }, { v: 'all', label: 'All units' }], v => state.scope === v, v => {
      state.scope = v;
      update('calc');
    });
  }

  // The model card and depth chart depend only on the model and its formats.
  function renderModelSection() {
    renderModelCard();
    renderDepth(depthSeries(), state.model);
    el('depthCap').textContent = `share of the empty-context decode ceiling left as the context deepens · ${modelIds.length} models`;
    const colors = LAYOUT_COLOR();
    el('depthLegend').innerHTML = Object.entries(LAYOUT_LABEL)
      .map(([k, label]) => `<span><span class="swatch line" style="border-color:${colors[k]}"></span>${esc(label)}</span>`)
      .join('') + `<span style="color:var(--text)">heavier line: ${esc(MODELS[state.model].label)}</span>`;
  }

  function renderCeilTable(hwMatches) {
    const units = state.scope === 'all' ? model.UNITS : model.UNITS.filter(u => hwMatches.has(u.id));
    renderCeilingTable(model, state, units);
    const shown = units.filter(u => u.memoryBandwidthGBs).length;
    el('ceilScope').innerHTML =
      state.scope === 'all'
        ? `Showing all ${shown} devices with a bandwidth figure.`
        : `Showing the ${shown} devices that match the <a href="#hardware" data-tab="hardware">Hardware tab's filters</a>${hwMatches.size === model.UNITS.length ? ' (none set)' : ''}.`;
  }

  // ---- 3. Observations
  function renderObs() {
    const devices = [...new Set(model.LINES.flatMap(l => l.rig.units.map(u => u.unit)))].sort((a, b) => model.unitById[a].label.localeCompare(model.unitById[b].label));
    const dev = el('obsDevice');
    dev.innerHTML = `<option value="">All devices</option>` + devices.map(id => `<option value="${id}">${esc(model.unitById[id].label)}</option>`).join('');
    dev.value = state.obsDevice;
    dev.onchange = () => {
      state.obsDevice = dev.value;
      update('obs');
    };
    const openLabel = Object.fromEntries(model.LINES.filter(l => l.model == null && l.openModel).map(l => [l.openModel, openModelLabel(model, l) ?? l.openModel]));
    const labelOf = id => MODELS[id]?.label ?? openLabel[id];
    const models = [...new Set(model.LINES.map(l => l.model ?? l.openModel ?? ''))].sort((a, b) => (labelOf(a) ?? 'zz').localeCompare(labelOf(b) ?? 'zz'));
    const mod = el('obsModel');
    mod.innerHTML = `<option value="">All models</option>` + models.map(id => `<option value="${id || NO_MODEL}">${esc(id ? labelOf(id) ?? id : 'Not recorded')}</option>`).join('');
    mod.value = state.obsModel;
    mod.onchange = () => {
      state.obsModel = mod.value;
      update('obs');
    };
    chips('obsMetricChips', [{ v: 'all', label: 'All' }, { v: 'decode', label: 'Decode' }, { v: 'prefill', label: 'Prefill' }, { v: 'ttft', label: 'First token' }], v => state.obsMetric === v, v => {
      state.obsMetric = v;
      update('obs');
    });
    chips('obsProvChips', [{ v: 'all', label: 'All' }, { v: 'witnessed', label: 'Witnessed' }, { v: 'reported', label: 'Reported' }], v => state.obsProv === v, v => {
      state.obsProv = v;
      update('obs');
    });
    chips('obsSpecChips', [{ v: 'all', label: 'All' }, { v: 'on', label: 'With speculation' }, { v: 'off', label: 'Without' }], v => state.obsSpec === v, v => {
      state.obsSpec = v;
      update('obs');
    });
    renderObservations(model, state);
  }

  /**
   * Re-render what a change can affect, and nothing else, so a slider drag
   * stays smooth:
   *   hw     hardware filters -- section 1, and the ceiling table it scopes
   *   model  model, weights, cache -- section 2 entire, and the rigs' ceilings
   *   calc   depth, cards, split, scope -- the ceiling table and the rigs
   *   obs    the observation filters -- section 3
   *   frontier  the quality index -- the frontier's chart and table
   *   all    everything (first load, a pasted link)
   */
  let hwOk = new Set();
  function update(scope = 'all') {
    const all = scope === 'all';
    if (all || scope === 'hw') hwOk = new Set(renderHardware().map(u => u.id));
    if (all || (scope !== 'obs' && scope !== 'frontier')) renderCeilControls();
    if (all || scope === 'model') renderModelSection();
    if (all || scope === 'hw' || scope === 'model' || scope === 'calc') renderCeilTable(hwOk);
    if (all || scope === 'obs') renderObs();
    if (all || scope === 'model' || scope === 'calc') renderCandidates(model, state);
    if (all) {
      renderCarriers(model);
      renderSystems(model);
    }
    if ((all || scope === 'model' || scope === 'frontier') && model.QIS.length) {
      const qi = model.QIS.find(q => q.id === state.qi) ?? model.QI;
      chips('qiChips', model.QIS.map(q => ({ v: q.id, label: `${q.short} v${q.version}`, title: q.label })), v => v === qi.id, v => {
        state.qi = v === model.QI.id ? null : v;
        update('frontier');
      });
      const fr = model.FRONTIERS[qi.id];
      chips(
        'frowChips',
        [
          { v: 'now', label: `On it now (${fr.filter(p => p.onFrontier).length})`, title: 'No model of its size or smaller scores higher today' },
          { v: 'ever', label: `On it at release (${fr.filter(p => p.onFrontier || !p.neverOn).length})`, title: 'Nothing as small or smaller had scored higher when it came out; includes those still on it' },
          { v: 'all', label: `All scored (${fr.length})`, title: 'Every open model with a score on this index' },
        ],
        v => v === state.frows,
        v => {
          state.frows = v;
          update('frontier');
        },
      );
      renderFrontier(fr, rigCapacityLines(model, bpwOf(state.weights).bpw), qi);
      renderFrontierTable(model, state, qi);
    }
    writeState(state);
  }

  // A slider fires on every pixel of a drag; render at most once a frame.
  const pending = new Set();
  const updateSoon = scope => {
    if (pending.has(scope)) return;
    pending.add(scope);
    if (pending.size > 1) return;
    requestAnimationFrame(() => {
      const scopes = [...pending];
      pending.clear();
      scopes.forEach(update);
    });
  };

  // Slider scales come from the catalog's own extents, rounded outward, so a
  // card added beyond today's range is still reachable.
  const extent = (get, pad = 1) => {
    const v = model.UNITS.map(get).filter(x => x > 0);
    return [niceBound(Math.min(...v) / pad, false), niceBound(Math.max(...v) * pad, true)];
  };
  const [bwLo, bwHi] = extent(u => u.memoryBandwidthGBs);
  const [memLo, memHi] = extent(u => u.memoryGB);
  const [priceLo, priceHi] = extent(u => u.street);
  // Link groups count cards, so that scale is linear and whole; host links run
  // from a mining card's PCIe 1.0 x4 to PCIe 5.0 x16, so that one is a log scale.
  const linkHi = Math.max(8, ...model.UNITS.map(u => u.link ?? 0));
  const [hostLo, hostHi] = model.UNITS.some(u => u.hostGBs) ? extent(u => u.hostGBs) : [1, 100];
  let lastCards = state.cards === 'auto' ? 4 : Number(state.cards);
  const sliders = {
    bw: rangeSlider(el('bwRange'), { min: bwLo, max: bwHi, log: true, snap: snapBandwidth, unit: 'GB/s', label: 'memory bandwidth', onChange: ([a, b], live) => {
      state.bwMin = a;
      state.bwMax = b;
      live ? updateSoon('hw') : update('hw');
    } }),
    mem: rangeSlider(el('memRange'), { min: memLo, max: memHi, log: true, snap: snapMemory, unit: 'GB', label: 'memory per card', onChange: ([a, b], live) => {
      state.memMin = a;
      state.memMax = b;
      live ? updateSoon('hw') : update('hw');
    } }),
    price: rangeSlider(el('priceRange'), { min: priceLo, max: priceHi, log: true, snap: snapPrice, unit: 'USD', label: 'street price per card', onChange: ([a, b], live) => {
      state.priceMin = a;
      state.priceMax = b;
      live ? updateSoon('hw') : update('hw');
    } }),
    link: rangeSlider(el('linkRange'), { min: 0, max: linkHi, snap: Math.round, unit: 'cards', label: 'cards joined without PCIe', onChange: ([a, b], live) => {
      state.linkMin = a;
      state.linkMax = b;
      live ? updateSoon('hw') : update('hw');
    } }),
    host: rangeSlider(el('hostRange'), { min: hostLo, max: hostHi, log: true, snap: v => (v < 10 ? Math.round(v * 2) / 2 : Math.round(v)), unit: 'GB/s', label: 'PCIe host link each way', onChange: ([a, b], live) => {
      state.hostMin = a;
      state.hostMax = b;
      live ? updateSoon('hw') : update('hw');
    } }),
    depth: slider(el('depthSlider'), { min: DEFAULTS.depthMin, max: DEFAULTS.depthMax, log: true, snap: snapDepth, format: fmtDepth, label: 'context depth', onChange: (v, live) => {
      state.depth = v;
      live ? updateSoon('calc') : update('calc');
    } }),
    cards: slider(el('cardSlider'), { min: 1, max: CARD_STEPS.at(-1), step: 1, format: n => `${n} card${n === 1 ? '' : 's'}`, disabledText: 'fewest', label: 'cards', onChange: (v, live) => {
      lastCards = v;
      state.cards = String(v);
      live ? updateSoon('calc') : update('calc');
    } }),
  };
  el('cardsAuto').addEventListener('change', e => {
    state.cards = e.target.checked ? 'auto' : String(lastCards);
    update('calc');
  });

  // Controls that are not chip rows.
  // Built once and only shown or hidden: a button rebuilt by the render its own
  // click triggers can vanish between mousedown and click.
  el('hwReset').addEventListener('click', () => {
    Object.assign(state, { fmt: new Set(), fmtUnknownOk: false, bwMin: null, bwMax: null, memMin: null, memMax: null, priceMin: null, priceMax: null, linkMin: null, linkMax: null, hostMin: null, hostMax: null, formsOff: new Set(), vendorsOff: new Set() });
    update('hw');
  });
  el('fmtUnknownOk').addEventListener('change', e => {
    state.fmtUnknownOk = e.target.checked;
    update('hw');
  });
  // Headers are rebuilt on every render, so the click is delegated.
  el('hwTable').querySelector('thead').addEventListener('click', e => {
    const key = e.target.closest('th')?.dataset.sortkey;
    if (!key) return;
    state.hwSort = state.hwSort.key === key ? { key, dir: state.hwSort.dir === 'desc' ? 'asc' : 'desc' } : { key, dir: key === 'label' ? 'asc' : 'desc' };
    update('hw');
  });
  // The ceilings table sorts one way per column, best first.
  el('ceilTable').querySelector('thead').addEventListener('click', e => {
    const key = e.target.closest('th')?.dataset.csort;
    if (!key || key === state.ceilSort) return;
    state.ceilSort = key;
    update('calc');
  });
  // ---- tabs
  /** The tab holding an element, for anchors written before the page had tabs (#rigs, #carrier-...). */
  const tabOf = id => {
    const target = id && document.getElementById(id);
    return target?.closest('[role="tabpanel"]')?.id ?? null;
  };
  function showTab(id, { focus = false } = {}) {
    if (!TABS.includes(id)) id = DEFAULTS.tab;
    state.tab = id;
    for (const t of TABS) {
      const panel = el(t);
      const btn = el(`tab-${t}`);
      const on = t === id;
      panel.hidden = !on;
      btn.setAttribute('aria-selected', String(on));
      btn.tabIndex = on ? 0 : -1;
      if (on && focus) btn.focus();
    }
    el('sharedSettings').hidden = !SETTINGS_TABS.has(id);
    keepTabInBar();
    // A chart drawn while its tab was hidden sized itself to nothing.
    requestAnimationFrame(resizeCharts);
    writeState(state);
  }
  const tablist = document.querySelector('[role="tablist"]');
  /** On a narrow screen the tab bar scrolls sideways: keep the open tab in view in it. */
  function keepTabInBar() {
    const btn = el(`tab-${state.tab}`);
    const b = btn.getBoundingClientRect();
    const bar = tablist.getBoundingClientRect();
    if (b.left < bar.left) tablist.scrollLeft -= bar.left - b.left + 8;
    else if (b.right > bar.right) tablist.scrollLeft += b.right - bar.right + 8;
  }
  // Web fonts widen the buttons after the first layout.
  document.fonts?.ready.then(keepTabInBar);
  /** A new tab starts at its top: scrolled deep into one tab, a switch would land mid-way down the next. */
  const toTabTop = () => {
    // The bar itself is sticky, so measure from the marker just above it.
    const top = el('tabTop').getBoundingClientRect().top + window.scrollY;
    if (window.scrollY > top) window.scrollTo({ top });
  };
  tablist.addEventListener('click', e => {
    const t = e.target.closest('[role="tab"]')?.dataset.tab;
    if (!t) return;
    showTab(t);
    toTabTop();
  });
  tablist.addEventListener('keydown', e => {
    const i = TABS.indexOf(state.tab);
    const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: TABS.length - 1 }[e.key];
    if (next == null) return;
    e.preventDefault();
    showTab(TABS[(next + TABS.length) % TABS.length], { focus: true });
  });
  // Links into another tab ("the Hardware tab's filters") switch tabs instead of jumping.
  document.addEventListener('click', e => {
    const a = e.target.closest('a[data-tab]');
    if (!a) return;
    e.preventDefault();
    showTab(a.dataset.tab);
    el(a.dataset.tab).scrollIntoView({ block: 'start' });
  });
  /** Open the tab an anchor lives in and bring the anchor into view. */
  function openAnchor(id) {
    const t = tabOf(id);
    if (!t) return false;
    showTab(t);
    requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ block: 'start' }));
    return true;
  }

  window.addEventListener('hashchange', () => {
    // An anchor link (#rigs, #carrier-aom_sxmv) opens its tab, then the view
    // goes back in the address so a copied link still carries it.
    if (!isStateHash(location.hash.slice(1))) {
      openAnchor(decodeURIComponent(location.hash.slice(1)));
      return writeState(state);
    }
    Object.assign(state, readState());
    checkDrive();
    if (state.cards !== 'auto') lastCards = Number(state.cards);
    update();
    showTab(state.tab);
  });

  update();
  {
    const raw = location.hash.slice(1);
    if (raw && !isStateHash(raw) && openAnchor(decodeURIComponent(raw))) writeState(state);
    else showTab(state.tab);
  }
} catch (err) {
  fail(err);
}
