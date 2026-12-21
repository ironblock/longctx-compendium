// Chart.js configuration for the two charts. Colours are read from CSS custom
// properties so the palette lives in one place (assets/styles.css), and every
// value a chart shows is also in a table beside it.

/* global Chart */

const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const charts = {};
// Canvas text gets no CSS fallback, so name one; and keep chart text in the page's faces.
if (typeof Chart !== 'undefined') {
  Chart.defaults.font.family = '"IBM Plex Sans", system-ui, sans-serif';
  Chart.defaults.color = css('--muted');
}

/**
 * Create a chart once, then update it in place: rebuilding a chart on every
 * slider movement costs a canvas, a layout pass and an animation frame each.
 */
/** Resize every chart whose canvas is showing: one drawn inside a hidden tab measured nothing. */
export function resizeCharts() {
  for (const c of Object.values(charts)) if (c.canvas?.offsetParent) c.resize();
}

function mount(id, config) {
  const c = charts[id];
  if (c && c.config.type === config.type) {
    c.data = config.data;
    c.options = config.options;
    c.update('none');
    return c;
  }
  c?.destroy();
  charts[id] = new Chart(document.getElementById(id), config);
  return charts[id];
}

const fmtNum = v => (v >= 1000 ? `${(v / 1000).toFixed(v >= 10000 ? 0 : 1)}K` : String(Math.round(v * 10) / 10));
/** Context depths are powers of two: 4096 is "4K", 262144 is "256K", 1048576 is "1M". */
const fmtTokens = v => (v >= 1048576 ? `${v / 1048576}M` : v >= 1024 ? `${Math.round(v / 1024)}K` : String(v));

function axisBase() {
  return {
    grid: { color: css('--line'), drawTicks: false },
    border: { color: css('--line') },
    ticks: { color: css('--muted'), font: { family: '"Space Mono", ui-monospace, monospace', size: 10 }, padding: 6 },
    title: { display: true, color: css('--muted'), font: { family: '"Space Mono", ui-monospace, monospace', size: 10.5 } },
  };
}

function tooltipBase() {
  return {
    backgroundColor: '#0b1019',
    borderColor: css('--line'),
    borderWidth: 1,
    titleColor: css('--text'),
    bodyColor: css('--muted'),
    titleFont: { family: 'IBM Plex Sans', size: 12, weight: '600' },
    bodyFont: { family: 'Space Mono', size: 11 },
    padding: 10,
    displayColors: false,
  };
}

/** "RTX PRO 5000 Blackwell 48GB" and "RTX PRO 5000 Blackwell 72GB" join as "RTX PRO 5000 Blackwell 48GB / 72GB". */
const joinLabels = names =>
  names
    .map((n, i) => {
      if (i === 0) return n;
      const a = names[0].split(' ');
      const b = n.split(' ');
      let k = 0;
      while (k < b.length - 1 && a[k] === b[k]) k++;
      return b.slice(k).join(' ');
    })
    .join(' / ');

/**
 * Direct labels for the highlighted points only, placed greedily so no two
 * collide: right of the point, then left, above, below; a label with nowhere
 * to go is dropped, and the tooltip and table still carry it.
 */
const pointLabels = {
  id: 'pointLabels',
  afterDatasetsDraw(chart) {
    const ds = chart.data.datasets.findIndex(d => d.labelPoints);
    if (ds < 0) return;
    const { ctx, chartArea: a } = chart;
    const meta = chart.getDatasetMeta(ds);
    ctx.save();
    ctx.font = '11px "IBM Plex Sans", system-ui, sans-serif';
    ctx.fillStyle = css('--text');
    ctx.textBaseline = 'middle';
    const placed = [];
    const hits = (r) => placed.some(p => r.x < p.x + p.w && r.x + r.w > p.x && r.y < p.y + p.h && r.y + r.h > p.y);
    const pts = meta.data.map((el, i) => ({ el, d: chart.data.datasets[ds].data[i] })).sort((p, q) => q.d.y - p.d.y);
    // markers themselves are obstacles too
    for (const { el } of pts) placed.push({ x: el.x - 5, y: el.y - 5, w: 10, h: 10 });
    // Units on the same spot (one card in two memory sizes, the A800 on the
    // A100's chip) share a label; apart, the second lands by someone else's dot.
    const groups = [];
    for (const p of pts) {
      const g = groups.find(([q]) => Math.abs(q.el.x - p.el.x) < 3 && Math.abs(q.el.y - p.el.y) < 3);
      if (g) g.push(p);
      else groups.push([p]);
    }
    for (const g of groups) {
      const { el } = g[0];
      const names = g.map(({ d }) => d.short ?? d.label);
      // A shared label too long to fit anywhere shortens to "first +N".
      const texts = names.length > 1 ? [joinLabels(names), `${names[0]} +${names.length - 1}`] : names;
      const h = 14;
      for (const text of texts) {
        const w = ctx.measureText(text).width + 4;
        const tries = [
          { x: el.x + 8, y: el.y - h / 2 },
          { x: el.x - 8 - w, y: el.y - h / 2 },
          { x: el.x - w / 2, y: el.y - 10 - h },
          { x: el.x - w / 2, y: el.y + 10 },
        ];
        const spot = tries.find(r => r.x >= a.left && r.x + w <= a.right && r.y >= a.top && r.y + h <= a.bottom && !hits({ ...r, w, h }));
        if (!spot) continue;
        placed.push({ ...spot, w, h });
        ctx.fillText(text, spot.x + 2, spot.y + h / 2);
        break;
      }
    }
    ctx.restore();
  },
};

/**
 * Bandwidth (what decode is bound by) against dense matrix throughput at one
 * precision (what prefill is bound by), one point per unit. Emphasis rather
 * than identity: units matching the hardware filter are the accent colour and
 * labelled, everything else is a muted point that only the tooltip names.
 */
/**
 * The figure a unit is plotted at: its dense matrix rate, or, on a card with no
 * matrix units at all, its shader-ALU (vector) rate, which is what bounds its
 * prefill (ceiling.js vectorBound uses the same rule).
 */
export function scatterKey(u, precision) {
  const v = u.compute?.values ?? {};
  if (v[precision] != null) return precision;
  const fmt = Object.values(u.formats ?? {});
  const matrixless = fmt.length > 0 && fmt.every(s => s === 'absent');
  return matrixless && v[`${precision}:vector`] != null ? `${precision}:vector` : null;
}

export function renderScatter(units, matchIds, precision) {
  // "RTX 3090 24GB" labels as "RTX 3090", but not where the memory is what tells
  // two units apart (three M3 Ultras), and never as a dangling "..., up to".
  const trim = u => u.short ?? u.label.replace(/(,\s*up to)?\s*\d+\s*GB$/, '');
  const seen = new Map();
  for (const u of units) seen.set(trim(u), (seen.get(trim(u)) ?? 0) + 1);
  const shortLabel = u => (seen.get(trim(u)) > 1 ? u.label : trim(u));
  const point = u => {
    const key = scatterKey(u, precision);
    return {
      x: u.memoryBandwidthGBs,
      y: u.compute.values[key],
      label: u.label,
      short: shortLabel(u),
      arch: u.archLabel,
      mem: u.memoryGB,
      gpus: u.gpus,
      vendor: u.vendor ?? 'Other',
      vector: key.endsWith(':vector'),
      unofficial: !!u.compute.unofficial?.includes(key),
    };
  };
  const plotted = units.filter(u => u.memoryBandwidthGBs && scatterKey(u, precision));
  // Lowest first, so a point drawn over another is the higher one, which is
  // also the one pointLabels names: a label never sits on someone else's colour.
  const byY = (a, b) => a.y - b.y;
  const on = plotted.filter(u => matchIds.has(u.id)).map(point).sort(byY);
  const off = plotted.filter(u => !matchIds.has(u.id)).map(point).sort(byY);
  const unit = precision.startsWith('int') ? 'TOPS' : 'TFLOPS';
  // Several units can sit under the cursor at once; then each block names its
  // own. Chart.js builds the title before the body, so the title sets this.
  let several = false;

  mount('scatterChart', {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'Other units',
          data: off,
          // Colour follows the vendor whether or not the point matches; matching is solid and labelled.
          backgroundColor: c => (c.raw?.vector ? css('--panel') : fade(vendorColor(c.raw?.vendor), 0.35)),
          borderColor: c => (c.raw?.vector ? fade(vendorColor(c.raw?.vendor), 0.35) : css('--panel')),
          borderWidth: 2,
          pointRadius: 5,
          pointHoverRadius: 7,
          pointHitRadius: 12,
        },
        {
          label: 'Matches the filter',
          data: on,
          labelPoints: true,
          backgroundColor: c => (c.raw?.vector ? css('--panel') : vendorColor(c.raw?.vendor)),
          borderColor: c => (c.raw?.vector ? vendorColor(c.raw?.vendor) : css('--panel')),
          borderWidth: 2,
          pointRadius: 6,
          pointHoverRadius: 8,
          pointHitRadius: 12,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      layout: { padding: { right: 8, top: 6 } },
      plugins: {
        legend: { display: false },
        tooltip: {
          ...tooltipBase(),
          callbacks: {
            title: items => {
              several = items.length > 1;
              return several ? `${items.length} units here` : items[0].raw.label;
            },
            label: it => [
              ...(several ? [it.raw.label] : []),
              `${it.raw.vendor} · ${it.raw.arch ?? 'generation not recorded'}`,
              `${it.raw.x.toLocaleString()} GB/s · ${it.raw.mem ?? '?'} GB${it.raw.gpus > 1 ? ` per GPU, ${it.raw.gpus} per board` : ''}`,
              `${it.raw.y.toLocaleString()} ${unit} ${it.raw.vector ? 'vector' : 'dense'} ${precision.toUpperCase()}${it.raw.unofficial ? ' (unofficial)' : ''}`,
              ...(it.raw.vector ? ['no matrix units: shader-ALU rate'] : []),
            ],
          },
        },
      },
      scales: {
        x: {
          type: 'logarithmic',
          ...axisBase(),
          title: { ...axisBase().title, text: 'memory bandwidth, GB/s (log) → bounds decode' },
          ticks: { ...axisBase().ticks, callback: v => ([250, 500, 1000, 2000, 4000, 8000].includes(v) ? fmtNum(v) : '') },
        },
        y: {
          type: 'logarithmic',
          ...axisBase(),
          title: { ...axisBase().title, text: `dense ${precision.toUpperCase()} ${unit} (log) → bounds prefill` },
          ticks: { ...axisBase().ticks, callback: v => (/^(1|2|5)/.test(String(v)) ? fmtNum(v) : '') },
        },
      },
    },
    plugins: [pointLabels],
  });
  return {
    plotted: plotted.length,
    on: on.length,
    unofficial: plotted.filter(u => u.compute.unofficial?.includes(scatterKey(u, precision))).length,
    vector: plotted.filter(u => scatterKey(u, precision).endsWith(':vector')).length,
  };
}

/** One colour per vendor, from the brand-colour tokens; anything unlisted gets the muted mark. */
export const VENDOR_TOKENS = { NVIDIA: '--v-nvidia', AMD: '--v-amd', Intel: '--v-intel', Apple: '--v-apple' };
export const vendorColor = v => css(VENDOR_TOKENS[v] ?? '--mute-mark');
/** A hex colour at an alpha, for marks that should recede. */
const fade = (hex, a) => {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
};

export const LAYOUT_COLOR = () => ({ full: css('--s1'), sliding: css('--s2'), linear: css('--s3') });

/**
 * Share of the empty-context decode ceiling left at each depth, one line per
 * model, coloured by attention layout -- the property that decides the slope.
 * The selected model is drawn heavier and labelled at its end.
 */
export function renderDepth(series, selectedId) {
  const colors = LAYOUT_COLOR();
  const datasets = series
    .slice()
    .sort((a, b) => (a.id === selectedId) - (b.id === selectedId))
    .map(s => {
      const sel = s.id === selectedId;
      return {
        label: s.label,
        layout: s.layout,
        data: s.points,
        borderColor: sel ? colors[s.layout] : colors[s.layout] + '73',
        backgroundColor: colors[s.layout],
        borderWidth: sel ? 3 : 1.5,
        pointRadius: 0,
        pointHoverRadius: 4,
        pointHitRadius: 8,
        tension: 0,
        selected: sel,
      };
    });
  mount('depthChart', {
    type: 'line',
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      parsing: false,
      interaction: { mode: 'nearest', intersect: false },
      layout: { padding: { right: 12 } },
      plugins: {
        legend: { display: false },
        tooltip: {
          ...tooltipBase(),
          callbacks: {
            title: items => items[0].dataset.label,
            label: it => `${fmtTokens(it.raw.x)} tokens deep: ${Math.round(it.raw.y)}% of the empty-context ceiling`,
          },
        },
      },
      scales: {
        x: {
          type: 'logarithmic',
          min: 1024,
          ...axisBase(),
          title: { ...axisBase().title, text: 'context depth, tokens (log)' },
          ticks: { ...axisBase().ticks, callback: v => ([1024, 4096, 16384, 65536, 262144, 1048576].includes(v) ? fmtTokens(v) : '') },
          afterBuildTicks: axis => {
            axis.ticks = [1024, 4096, 16384, 65536, 262144, 1048576].filter(v => v >= axis.min && v <= axis.max).map(v => ({ value: v }));
          },
        },
        y: {
          min: 0,
          max: 100,
          ...axisBase(),
          title: { ...axisBase().title, text: '% of the empty-context decode ceiling' },
          ticks: { ...axisBase().ticks, stepSize: 25, callback: v => `${v}%` },
        },
      },
    },
    plugins: [
      {
        id: 'endLabel',
        afterDatasetsDraw(chart) {
          const i = chart.data.datasets.findIndex(d => d.selected);
          if (i < 0) return;
          const el = chart.getDatasetMeta(i).data.at(-1);
          if (!el) return;
          const { ctx } = chart;
          ctx.save();
          ctx.font = '600 11px "IBM Plex Sans", system-ui, sans-serif';
          ctx.fillStyle = css('--text');
          const text = chart.data.datasets[i].label;
          const w = ctx.measureText(text).width;
          ctx.textBaseline = 'bottom';
          ctx.fillText(text, Math.min(el.x - w, chart.chartArea.right - w), el.y - 6);
          ctx.restore();
        },
      },
    ],
  });
}

/**
 * Vertical dashed lines at the parameter counts each rig's memory holds, with
 * their labels stacked at the top so neighbouring rigs do not overprint.
 */
const capacityLines = {
  id: 'capacityLines',
  afterDatasetsDraw(chart, _args, opts) {
    const lines = opts?.lines ?? [];
    if (!lines.length) return;
    const { ctx, chartArea: a, scales } = chart;
    ctx.save();
    ctx.font = '10px "Space Mono", ui-monospace, monospace';
    ctx.textBaseline = 'top';
    const used = [];
    for (const l of [...lines].sort((p, q) => p.x - q.x)) {
      const x = scales.x.getPixelForValue(l.x);
      if (!(x >= a.left && x <= a.right)) continue;
      ctx.strokeStyle = css('--mute-mark');
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.moveTo(x, a.top);
      ctx.lineTo(x, a.bottom);
      ctx.stroke();
      ctx.setLineDash([]);
      const w = ctx.measureText(l.label).width + 4;
      const left = x + w + 2 > a.right ? x - w - 2 : x + 3;
      let row = 0;
      while (used.some(u => u.row === row && left < u.r && left + w > u.l)) row++;
      used.push({ row, l: left, r: left + w });
      ctx.fillStyle = css('--muted');
      ctx.fillText(l.label, left + 2, a.top + 2 + row * 13);
    }
    ctx.restore();
  },
};

/**
 * A model whose total includes lookup tables (host RAM) gets a short solid
 * whisker from its total back to what has to sit in GPU memory.
 */
const gpuWhiskers = {
  id: 'gpuWhiskers',
  afterDatasetsDraw(chart) {
    const { ctx, chartArea: a, scales } = chart;
    ctx.save();
    ctx.strokeStyle = css('--muted');
    ctx.lineWidth = 1.5;
    for (const ds of chart.data.datasets) {
      for (const p of ds.data) {
        if (!p?.gpuX || p.gpuX >= p.x) continue;
        const x0 = scales.x.getPixelForValue(p.gpuX);
        const x1 = scales.x.getPixelForValue(p.x);
        const y = scales.y.getPixelForValue(p.y);
        if (!(y >= a.top && y <= a.bottom)) continue;
        ctx.beginPath();
        ctx.moveTo(Math.max(a.left, x0), y);
        ctx.lineTo(x1, y);
        ctx.moveTo(x0, y - 4);
        ctx.lineTo(x0, y + 4);
        ctx.stroke();
      }
    }
    ctx.restore();
  },
};

/**
 * Open-weight models by total parameters against the quality index, the
 * frontier drawn as a staircase through the models nothing smaller beats.
 */
export function renderFrontier(points, lines, qi) {
  const pt = p => ({
    x: p.total / 1e9,
    y: p.best.value,
    label: p.label,
    short: p.label,
    creator: p.creator,
    active: p.active,
    released: p.released,
    variant: p.best.variant,
    on: p.onFrontier,
    gpuX: p.lookup ? p.gpu / 1e9 : null,
  });
  const on = points.filter(p => p.onFrontier).map(pt);
  const off = points.filter(p => !p.onFrontier).map(pt);
  const fmtB = v => (v >= 1000 ? `${(v / 1000).toFixed(v >= 10000 ? 0 : 1)}T` : `${v >= 10 ? Math.round(v) : v}B`);
  mount('frontierChart', {
    type: 'scatter',
    data: {
      datasets: [
        {
          type: 'line',
          label: 'Frontier',
          data: on.map(p => ({ x: p.x, y: p.y })),
          stepped: 'before',
          borderColor: fade(css('--s1'), 0.6),
          borderWidth: 1.5,
          pointRadius: 0,
          fill: false,
        },
        {
          label: 'Beaten by a model no larger',
          data: off,
          backgroundColor: fade(css('--mute-mark'), 0.5),
          borderColor: css('--panel'),
          borderWidth: 2,
          pointRadius: 5,
          pointHoverRadius: 7,
          pointHitRadius: 12,
        },
        {
          label: 'On the frontier',
          data: on,
          labelPoints: true,
          backgroundColor: css('--s1'),
          borderColor: css('--panel'),
          borderWidth: 2,
          pointRadius: 6,
          pointHoverRadius: 8,
          pointHitRadius: 12,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      layout: { padding: { right: 8, top: 6 } },
      plugins: {
        legend: { display: false },
        capacityLines: { lines },
        tooltip: {
          ...tooltipBase(),
          filter: it => it.dataset.type !== 'line',
          callbacks: {
            title: items => items[0]?.raw?.label ?? '',
            label: it => [
              `${it.raw.creator} · released ${it.raw.released}`,
              `${fmtB(it.raw.x)} total${it.raw.active ? ` · ${fmtB(it.raw.active / 1e9)} active` : ''}`,
              ...(it.raw.gpuX ? [`${fmtB(it.raw.gpuX)} on the GPUs; the rest is lookup tables, kept in host RAM or read from SSD`] : []),
              `${qi?.label ?? 'index'} v${qi?.version}: ${it.raw.y} (${it.raw.variant})`,
              it.raw.on ? 'on the frontier' : 'a model no larger scores higher',
            ],
          },
        },
      },
      scales: {
        x: {
          type: 'logarithmic',
          ...axisBase(),
          title: { ...axisBase().title, text: 'total parameters (log) → memory needed' },
          ticks: { ...axisBase().ticks, callback: v => ([1, 3, 10, 30, 100, 300, 1000, 3000, 10000].includes(v) ? fmtB(v) : '') },
        },
        y: {
          ...axisBase(),
          // A fitted scale has no meaningful zero, so it is drawn around its data.
          beginAtZero: qi?.scale?.kind !== 'anchored',
          title: { ...axisBase().title, text: `${qi?.label ?? 'quality index'} v${qi?.version ?? '?'}` },
        },
      },
    },
    plugins: [pointLabels, capacityLines, gpuWhiskers],
  });
}
