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
 *   3. a card on the same die (a Max-Q edition, a Ti refresh) running this
 *      model, then running any model, where the catalog links one,
 *   4. any card of this chip generation,
 *   5. every card in the ledger.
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
 *
 * A prefill share is a share of the card's rate at the precision the reading's
 * engine multiplied in: llama.cpp's K-quants at INT8, ExLlamaV3 at FP16. Before
 * a share is applied to a ceiling at another precision it is converted through
 * the throughput the reading reached (its share times its own rate, over the
 * card's rate at the other precision), so an FP16 engine's 45% does not become
 * 45% of a rate twice as high. A card with no rating at that precision cannot
 * be converted and gives no vote.
 */

/** Fewest serving lines a level needs before it is used. */
export const MIN_LINES = { model: 1, unit: 2, 'chip-model': 1, chip: 2, arch: 2, ledger: 1 };

const median = xs => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  const h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
};

const decodeShare = p =>
  p.metric === 'decode' && p.ratio != null && (p.streams ?? 1) === 1 && p.basis !== 'aggregate' && !p.ceiling?.speculative && !p.ceiling?.offload;
const prefillShare = p => p.metric === 'prefill' && p.ratio != null && !p.ceiling?.offload;

/** A card's rated matrix (or vector) throughput at one precision key, in tera-ops. */
const rated = (unit, key) => (key ? unit?.compute?.values?.[key] ?? null : null);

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
    const pp = pts.filter(prefillShare);
    const p = pp.map(p => Math.min(p.ratio, 1));
    // One line runs one format on one card, so its readings share a precision.
    const prefillKey = pp.find(p => p.ceiling?.opsKey)?.ceiling.opsKey ?? null;
    if (d.length || p.length) {
      votes.push({ line: l.id, unit: unit.id, arch: unit.arch ?? null, model: l.model ?? null, multi: cards > 1, decode: median(d), decodeN: d.length, prefill: median(p), prefillN: p.length, prefillKey, card: unit });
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
function shareAt(index, metric, { unit, arch, model, multi, sibling = null, precision = null }) {
  // A prefill vote at another precision is converted through the throughput it
  // reached; one whose card has no rating at the target precision drops out.
  const shareOf = v => {
    if (metric !== 'prefill' || !precision || !v.prefillKey || v.prefillKey === precision) return v[metric];
    const own = rated(v.card, v.prefillKey);
    const there = rated(v.card, precision);
    return own && there ? Math.min(1, (v.prefill * own) / there) : null;
  };
  const converted = v => metric === 'prefill' && precision && v.prefillKey && v.prefillKey !== precision;
  const has = v => v[metric] != null && shareOf(v) != null;
  const levels = [
    ['model', v => v.unit === unit && v.model === model && v.multi === multi],
    ['unit', v => v.unit === unit && v.multi === multi],
    // The same die under another name: its lines, with this card's own.
    ['chip-model', v => sibling != null && (v.unit === sibling || v.unit === unit) && v.model === model && v.multi === multi],
    ['chip', v => sibling != null && (v.unit === sibling || v.unit === unit) && v.multi === multi],
    ['arch', v => arch != null && v.arch === arch && v.multi === multi],
    ['ledger', v => v.multi === multi],
    // Too few multi-card lines: fall back to one-card ones, and say so.
    ['ledger-single', v => !v.multi],
  ];
  for (const [level, f] of levels) {
    const vs = index.votes.filter(v => f(v) && has(v));
    const need = MIN_LINES[level === 'ledger-single' ? 'ledger' : level];
    if (vs.length >= need) {
      const via = level.startsWith('chip') ? vs.find(v => v.unit === sibling)?.card?.label ?? sibling : null;
      return { share: median(vs.map(shareOf)), level, lines: vs.length, readings: vs.reduce((n, v) => n + v[`${metric}N`], 0), converted: vs.filter(converted).length, via };
    }
  }
  return null;
}

/**
 * Expected shares for one card running one model on `cards` cards. `precision`
 * is the rate key the prefill ceiling uses (the turn's prefillKey); without it
 * prefill shares are taken as they are.
 */
export function efficiencyFor(index, { unit, model, cards = 1, precision = null }) {
  const q = { unit: unit.id, arch: unit.arch ?? null, model, multi: cards > 1, sibling: unit.sameChipAs ?? null };
  return { decode: shareAt(index, 'decode', q), prefill: shareAt(index, 'prefill', { ...q, precision }), fixed: index.fixed };
}

/**
 * A turn at the expected shares: the fixed cost, then the new tokens at the
 * expected prefill rate, then the reply at the expected decode rate.
 *
 * The shares come from readings with nothing offloaded, so copies over the
 * host link are kept out of what they scale and added after it at the link's
 * rate: experts or the sparse layers' cache copied for prompt batches (at the
 * batch sizes turnCeiling gives), and cache misses in a decode step. llama.cpp
 * queues its expert copies on the compute stream, and 1Cat-vLLM's V4.1 build
 * stages the cache on it too, so both pay the copy and the compute one after
 * the other; the ceiling still takes them as overlapped. Everything else in a
 * ceiling, SSD reads and CPU-held experts' decode time included, is scaled.
 */
export function expectedTurn(turn, eff, { newTokens, outTokens }) {
  if (!turn || !eff?.decode?.share || !eff?.prefill?.share) return null;
  const compute = (turn.prefillComputeTps ?? turn.prefillTps) * eff.prefill.share;
  const prefillTps = 1 / (1 / compute + (turn.prefillCopySeconds ?? 0));
  const link = turn.decodeLinkSeconds ?? 0;
  const decodeTps = 1 / ((1 / turn.decodeTps - link) / eff.decode.share + link);
  const ttft = eff.fixed.seconds + newTokens / prefillTps;
  const write = outTokens / decodeTps;
  return { ttft, write, seconds: ttft + write, prefillTps, decodeTps, fixed: eff.fixed.seconds };
}
