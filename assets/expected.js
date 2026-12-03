/**
 * Expected figures: a ceiling scaled down by what recorded readings reach.
 *
 * A ceiling assumes perfect use of the hardware; real readings in the ledger
 * land well below it (decode at roughly half, prefill at a fraction). The
 * expected figure scales each ceiling by the share of it that readings reach,
 * taken from the most specific evidence available:
 *
 *   1. this card running this model,
 *   2. this card running any model,
 *   3. any card of this chip generation,
 *   4. every card in the ledger.
 *
 * Each serving line casts one vote (the median of its own readings), so a
 * line with many depths does not outweigh one with a single reading. One-card
 * and multi-card rigs are kept apart: splitting a model across cards costs
 * more than one card does. A turn also pays a fixed cost the ceilings leave
 * out (tokenizing, scheduling, sampling, the server's own work), taken from
 * measured first tokens on cache hits, less the prefill they did.
 *
 * Only readings with a ceiling of their own count: one stream, no drafter,
 * nothing offloaded to hardware the ceiling does not model.
 */

/** Fewest serving lines a level needs before it is used. */
export const MIN_LINES = { model: 1, unit: 2, arch: 2, ledger: 1 };

const median = xs => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  const h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
};

const decodeShare = p =>
  p.metric === 'decode' && p.ratio != null && (p.streams ?? 1) === 1 && p.basis !== 'aggregate' && !p.ceiling?.speculative && !p.ceiling?.offload;
const prefillShare = p => p.metric === 'prefill' && p.ratio != null && !p.ceiling?.offload;

/**
 * One record per serving line that has a usable reading: its card, chip
 * generation, model, whether it splits across cards, and the median share of
 * the ceiling its decode and prefill readings reach. Also the fixed cost of a
 * turn, from first tokens measured on cache hits.
 */
export function efficiencyIndex(lines, unitById) {
  const votes = [];
  const fixed = [];
  for (const l of lines) {
    const kinds = [...new Set(l.rig.units.map(u => u.unit))];
    if (kinds.length !== 1) continue;
    const unit = unitById[kinds[0]];
    if (!unit) continue;
    const cards = l.rig.units.reduce((n, u) => n + u.count, 0);
    const pts = l.points ?? [];
    const d = pts.filter(decodeShare).map(p => Math.min(p.ratio, 1));
    const p = pts.filter(prefillShare).map(p => Math.min(p.ratio, 1));
    if (d.length || p.length) {
      votes.push({ line: l.id, unit: unit.id, arch: unit.arch ?? null, model: l.model ?? null, multi: cards > 1, decode: median(d), decodeN: d.length, prefill: median(p), prefillN: p.length });
    }
    for (const t of pts) {
      const seen = t.value ?? (t.range ? t.range[0] : null);
      if (t.metric === 'ttft' && t.cache === 'hit' && seen != null && t.ceiling?.seconds != null) {
        fixed.push({ line: l.id, unit: unit.id, seconds: Math.max(0, seen - t.ceiling.seconds) });
      }
    }
  }
  return {
    votes,
    fixed: { seconds: median(fixed.map(f => f.seconds)) ?? 0, n: fixed.length, units: [...new Set(fixed.map(f => f.unit))] },
  };
}

/**
 * The share of a ceiling to expect for one metric, from the most specific
 * level with enough lines. Returns the share, the level it came from, and how
 * many lines and readings stand behind it.
 */
function shareAt(index, metric, { unit, arch, model, multi }) {
  const has = v => v[metric] != null;
  const levels = [
    ['model', v => v.unit === unit && v.model === model && v.multi === multi],
    ['unit', v => v.unit === unit && v.multi === multi],
    ['arch', v => arch != null && v.arch === arch && v.multi === multi],
    ['ledger', v => v.multi === multi],
    // Too few multi-card lines: fall back to one-card ones, and say so.
    ['ledger-single', v => !v.multi],
  ];
  for (const [level, f] of levels) {
    const vs = index.votes.filter(v => f(v) && has(v));
    const need = MIN_LINES[level === 'ledger-single' ? 'ledger' : level];
    if (vs.length >= need) {
      return { share: median(vs.map(v => v[metric])), level, lines: vs.length, readings: vs.reduce((n, v) => n + v[`${metric}N`], 0) };
    }
  }
  return null;
}

/** Expected shares for one card running one model on `cards` cards. */
export function efficiencyFor(index, { unit, model, cards = 1 }) {
  const q = { unit: unit.id, arch: unit.arch ?? null, model, multi: cards > 1 };
  return { decode: shareAt(index, 'decode', q), prefill: shareAt(index, 'prefill', q), fixed: index.fixed };
}

/**
 * A turn at the expected shares: the fixed cost, then the new tokens at the
 * expected prefill rate, then the reply at the expected decode rate.
 */
export function expectedTurn(turn, eff, { newTokens, outTokens }) {
  if (!turn || !eff?.decode?.share || !eff?.prefill?.share) return null;
  const prefillTps = turn.prefillTps * eff.prefill.share;
  const decodeTps = turn.decodeTps * eff.decode.share;
  const ttft = eff.fixed.seconds + newTokens / prefillTps;
  const write = outTokens / decodeTps;
  return { ttft, write, seconds: ttft + write, prefillTps, decodeTps, fixed: eff.fixed.seconds };
}
