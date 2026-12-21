#!/usr/bin/env node
// Proves tools/validate.mjs rejects the mistakes it claims to catch. A
// validator nobody has seen fail is just a script that prints a checkmark.
//
//   node tools/test-validate.mjs

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { MODELS } from '../assets/models.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const good = JSON.parse(fs.readFileSync(path.join(root, 'data/compendium.json'), 'utf8'));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'compendium-test-'));

const clone = () => JSON.parse(JSON.stringify(good));
const unit = (doc, id) => doc.units.find(u => u.id === id);
const arch = (doc, id) => doc.architectures.find(a => a.id === id);
const line = (doc, id) => doc.lines.find(l => l.id === id);
const candidate = (doc, id) => doc.candidates.find(c => c.id === id);
const carrier = (doc, id) => doc.carriers.find(k => k.id === id);
const fitOf = (doc, id, u) => carrier(doc, id).fits.find(f => f.unit === u);
// A first-party line with decode and prefill points.
const L = 'l_3090_27b_iq3s_dflash2';
// A reported line from a review site, single card, no depth on its decode point.
const R = 'x_5090_qwen3_32b_llamacpp';

// Each case breaks the data one way and names the substring the failure must
// mention, so a check that starts passing for the wrong reason still fails.
const CASES = [
  ['a same-chip link to a unit that does not exist', 'sameChipAs names unknown unit', d => {
    unit(d, 'rtx_pro_6000_maxq').sameChipAs = 'no_such_card';
  }],
  ['a same-chip link across generations', 'one die cannot be two generations', d => {
    unit(d, 'rtx_pro_6000_maxq').sameChipAs = 'rtx_3090';
  }],
  ['a same-chip link to a unit that links on', 'point at the unit with the evidence', d => {
    unit(d, 'rtx_pro_6000').sameChipAs = 'rtx_pro_6000_maxq';
  }],
  ['an estimated figure in the ledger', 'must be one of', d => {
    line(d, R).results[0].confidence = 'e';
  }],
  ['duplicate id across collections', 'duplicate id', d => {
    d.lines.push(clone().lines[0]);
  }],
  ['a unit id colliding with a line id', 'duplicate id', d => {
    unit(d, 'v100_sxm2').id = L;
  }],
  ['an architecture id colliding with a unit id', 'duplicate id', d => {
    arch(d, 'volta').id = 'v100_sxm2';
  }],
  ['misspelled field name', 'unknown property', d => {
    unit(d, 'rtx_pro_6000').memoryGb = 96;
  }],
  ['a unit naming a generation that does not exist', 'unknown architecture', d => {
    unit(d, 'rtx_pro_6000').arch = 'rubin';
  }],
  ['a rated figure its generation says cannot exist', 'says fp8 is absent', d => {
    unit(d, 'rtx_3090').compute.values.fp8 = 300;
  }],
  ['a format override with no note', 'without a note', d => {
    const u = unit(d, 'rtx_4090');
    u.formatOverrides = { fp4: 'native' };
    delete u.note;
  }],
  ['a format state outside the three allowed', 'must be one of', d => {
    arch(d, 'ampere').formats.fp8 = 'emulated';
  }],
  ['a generation with no sources', 'missing required property "sources"', d => {
    delete arch(d, 'ampere').sources;
  }],
  ['specs with no source', 'no sources[]', d => {
    const u = unit(d, 'pg199_card');
    delete u.sources;
    delete u.compute.source;
    u.tdpW = 350;
  }],
  ['negative power draw', 'must be > 0', d => {
    unit(d, 'rtx_3090').power.loadW = -1;
  }],
  ['fractional card count', 'expected integer', d => {
    line(d, L).rig.units[0].count = 1.5;
  }],
  ['release date that is not a date', 'does not match', d => {
    unit(d, 'rtx_pro_6000').released = 'spring 2025';
  }],
  ['an unofficial mark on a figure the card does not have', 'has no int4 figure', d => {
    unit(d, 'h20').compute.unofficial.push('int4');
  }],
  ['unofficial figures with no note saying where they come from', 'without a compute note', d => {
    delete unit(d, 'h20').compute.note;
  }],
  ['a direct link with no fabric named', 'without naming the fabric', d => {
    unit(d, 'rtx_3090').peerLink = { maxCards: 2, source: 'x' };
  }],
  ['a direct link with no source', 'missing required property "source"', d => {
    unit(d, 'rtx_3090').peerLink = { maxCards: 2, fabric: 'NVLink 3 bridge' };
  }],
  ['a link group size that is not smaller than the largest', 'not smaller than its maxCards', d => {
    unit(d, 'rtx_3090').peerLink = { maxCards: 2, options: [2], fabric: 'NVLink 3 bridge', source: 'x' };
  }],
  ['an integrated GPU with a PCIe host link', 'is an integrated GPU but records a PCIe host link', d => {
    Object.assign(unit(d, 'mac_m3_ultra'), { formFactor: { name: 'integrated', source: 'x' }, hostLink: { gen: 4, lanes: 16, source: 'x' } });
  }],
  ['a host link with lanes no slot has', 'must be one of [1,2,4,8,16]', d => {
    unit(d, 'rtx_3090').hostLink = { gen: 4, lanes: 12, source: 'x' };
  }],
  ['a multi-GPU board with no source', 'missing required property "source"', d => {
    unit(d, 'a16').board = { gpus: 4 };
  }],
  ['a "board" of one GPU', 'must be >= 2', d => {
    unit(d, 'a16').board.gpus = 1;
  }],
  ['an offload with no note', 'missing required property "note"', d => {
    line(d, L).offload = { to: 'Apple Neural Engine', metrics: ['prefill'] };
  }],
  ['unknown precision key shape', 'does not match', d => {
    unit(d, 'rtx_pro_6000').compute.values['FP 16'] = 250;
  }],
  ['line for a model with no shape entry', 'not in MODELS', d => {
    line(d, L).model = 'qwen99_100b';
  }],
  ['a line with no model and no note saying why', 'no modelNote', d => {
    line(d, R).model = null;
  }],
  ['an open-model link to a model that is not in openModels', 'is not in openModels', d => {
    line(d, R).model = null;
    line(d, R).modelNote = 'The calculator has no shape for it.';
    line(d, R).openModel = 'no_such_model';
  }],
  ['an open-model link on a line whose model has a shape', 'model already names it', d => {
    line(d, R).openModel = d.openModels[0].id;
  }],
  ['a weight format the ceiling code does not know', 'not in WEIGHT_FORMATS', d => {
    line(d, R).quant.key = 'q9_z';
  }],
  ['a line with no recorded date', 'missing required property "recorded"', d => {
    delete line(d, R).recorded;
  }],
  ['observed after it was recorded', 'after it was recorded', d => {
    line(d, R).observed = '2027-01';
  }],
  ['a parallel split on one card', 'single card', d => {
    line(d, R).parallel = { mode: 'tensor' };
  }],
  ['a point with no depth and no word on why', 'no depthNote', d => {
    delete line(d, R).results.find(r => r.depth == null).depthNote;
  }],
  ['line whose rig names a unit that does not exist', 'unknown unit', d => {
    line(d, L).rig.units[0].unit = 'nosuchcard';
  }],
  ['a point carrying both a value and a range', 'exactly one of value or range', d => {
    line(d, L).results[0].range = [70, 80];
  }],
  ['a point carrying neither value nor range', 'exactly one of value or range', d => {
    delete line(d, L).results[0].value;
  }],
  ['a reversed range', 'is reversed', d => {
    const r = line(d, 'l_ada48_flash_exl3_2p05_mtp3').results[0];
    r.range = [r.range[1], r.range[0]];
  }],
  ['aggregate claimed for one stream', 'one stream is per-stream', d => {
    line(d, L).results[0].basis = 'aggregate';
  }],
  ['prefill that does not say cold or new-tokens', 'prefillBasis', d => {
    delete line(d, L).results.find(r => r.metric === 'prefill').prefillBasis;
  }],
  ['a time to first token with no cache state', 'cache was hit, missed or restored', d => {
    line(d, L).results.push({ metric: 'ttft', depth: 100000, streams: 1, basis: 'per-stream', value: 0.8, confidence: 'm', newTokens: 20 });
  }],
  ['a time to first token with no new-token count', 'how many tokens were prefilled', d => {
    line(d, L).results.push({ metric: 'ttft', depth: 100000, streams: 1, basis: 'per-stream', value: 0.8, confidence: 'm', cache: 'hit' });
  }],
  ['an unknown new-token count with nothing said', 'no newTokensNote', d => {
    line(d, L).results.push({ metric: 'ttft', depth: 100000, streams: 1, basis: 'per-stream', value: 0.8, confidence: 'm', cache: 'hit', newTokens: null });
  }],
  ['a cache miss that prefilled less than the conversation', 'a cache miss prefills the whole conversation', d => {
    line(d, L).results.push({ metric: 'ttft', depth: 100000, streams: 1, basis: 'per-stream', value: 30, confidence: 'm', cache: 'miss', newTokens: 20 });
  }],
  ['a cache state on a decode point', 'only apply to ttft points', d => {
    line(d, L).results[0].cache = 'hit';
  }],
  ['a cache state the schema does not know', 'must be one of', d => {
    line(d, L).results.push({ metric: 'ttft', depth: 100000, streams: 1, basis: 'per-stream', value: 0.8, confidence: 'm', cache: 'warm', newTokens: 20 });
  }],
  ['a reuse record missing a case', 'missing required property "offload"', d => {
    line(d, L).reuse = { extension: 'reused', rollback: 'untested', toolsChange: 'recomputed' };
  }],
  ['the same point twice', 'repeats an earlier point', d => {
    line(d, L).results.push(JSON.parse(JSON.stringify(line(d, L).results[0])));
  }],
  ['an issue report with no reproduction status', 'reproduced', d => {
    line(d, L).provenance = { kind: 'issue-report', attestation: 'reported', source: 'https://example.invalid/issues/1' };
  }],
  ['attestation outside the declared set', 'must be one of', d => {
    line(d, L).provenance.attestation = 'vibes';
  }],
  ['a source kind outside the declared set', 'must be one of', d => {
    line(d, R).provenance.kind = 'modeled';
  }],
  ['a field the provenance no longer has', 'unknown property', d => {
    line(d, L).provenance.authorship = 'agent-authored';
  }],
  ['an issue report claimed as witnessed', 'cannot be witnessed', d => {
    line(d, L).provenance = { kind: 'issue-report', attestation: 'witnessed', source: 'https://example.invalid/issues/1', reproduced: false };
  }],
  ['a withdrawn line that never says why', 'never says why', d => {
    const l = line(d, L);
    l.status = 'withdrawn';
    delete l.hazards;
  }],
  ['a measured line with no results', 'no results', d => {
    line(d, L).results = [];
  }],
  ['draft acceptance above one', 'must be <=', d => {
    line(d, L).results[0].acceptance = 1.5;
  }],
  ['a candidate for a model with no shape entry', 'not in MODELS', d => {
    candidate(d, 'c_mi100x4').models = ['qwen99_100b'];
  }],
  ['a candidate id colliding with a line id', 'duplicate id', d => {
    candidate(d, 'c_mi100x4').id = L;
  }],
  ['an interconnect rating with no source', 'no source', d => {
    delete candidate(d, 'c_mi100x4').rig.interconnect.source;
  }],
  ['a bridge price range that runs backwards', 'is reversed', d => {
    candidate(d, 'c_mi100x4').rig.interconnect.costHighUsd = 100;
  }],
  ['a high bridge price with no low one', 'no low one', d => {
    delete candidate(d, 'c_mi100x4').rig.interconnect.costUsd;
  }],
  ['a rig on a carrier that does not exist', 'unknown carrier', d => {
    candidate(d, 'c_pg199x4_aomsxmv').rig.carrier = 'aom_sxm9';
  }],
  ['more GPUs than the carrier has slots', 'slot(s)', d => {
    candidate(d, 'c_v100x2_dual_pcie_carrier').rig.units[0].count = 3;
  }],
  ['a rig unit missing from its carrier\'s fit list', 'fit list', d => {
    const k = carrier(d, 'onecat_quad');
    k.fits = k.fits.filter(f => f.unit !== 'pg199_card');
  }],
  ['a rig on a carrier its unit is reported to fail on', 'reported not to work', d => {
    Object.assign(fitOf(d, 'onecat_quad', 'pg199_card'), { status: 'fails', source: 'https://example.com/' });
  }],
  ['a carrier rig restating the carrier\'s price', 'only add a note or p2p', d => {
    candidate(d, 'c_v100x4_aomsxmv').rig.interconnect = { costUsd: 900 };
  }],
  ['NVLink claimed for a module with no peer link', 'has no peer link', d => {
    fitOf(d, 'aom_sxmv', 'pg199_card').peer = 'nvlink';
  }],
  ['NVLink claimed on a carrier that wires none', 'wires none', d => {
    fitOf(d, 'sxm2_single_adapter', 'v100_sxm2').peer = 'nvlink';
  }],
  ['a fit for a module of another form factor', 'but the carrier takes SXM2', d => {
    carrier(d, 'aom_sxmv').fits.push({ unit: 'v100_pcie_32', status: 'untested', peer: 'pcie', note: 'x' });
  }],
  ['a verified fit with no source', 'needs a source', d => {
    delete fitOf(d, 'aom_sxmv', 'pg199_card').source;
  }],
  ['an untested fit that says nothing', 'needs a note', d => {
    delete fitOf(d, 'onecat_quad', 'pg199_card').note;
  }],
  ['carrier link figures with no source', 'no source', d => {
    delete carrier(d, 'onecat_quad').peer.source;
  }],
  ['a carrier price range that runs backwards', 'is reversed', d => {
    carrier(d, 'aom_sxmv').parts.highUsd = 10;
  }],
  ['an uplink shared by more GPUs than the carrier holds', 'share an uplink', d => {
    carrier(d, 'sxm2_single_adapter').hostLink.gpusPerUplink = 2;
  }],
  ['a carrier id colliding with a unit id', 'duplicate id', d => {
    carrier(d, 'aom_sxmv').id = 'v100_sxm2';
  }],
  ['a system with no host', 'describes no host', d => {
    delete carrier(d, 'dgx1_v100').host;
  }],
  ['a bare board describing a host', 'is not a system', d => {
    carrier(d, 'aom_sxmv').host = { cpu: 'x', chassis: 'x', source: 'x' };
  }],
  ['host memory above its own maximum', 'takes at most', d => {
    carrier(d, 'dgx_station_v100').host.memoryMaxGB = 128;
  }],
  ['a maximum power with no source', 'maximum power but no source', d => {
    delete carrier(d, 'dgx1_v100').power.source;
  }],
  ['Ethernet peers claimed on an NVLink board', 'over Ethernet on a carrier that wires none', d => {
    fitOf(d, 'dgx1_v100', 'v100_sxm2').peer = 'ethernet';
  }],
  ['a fabric peer for a module with no peer link', 'has no peer link', d => {
    delete unit(d, 'gaudi_hl205').peerLink;
  }],
  ['a bundled module the system does not take', 'not in the fit list', d => {
    carrier(d, 'smc_820gh_tnr2').pricing.modules[0].unit = 'gaudi3_hl338';
  }],
  ['more bundled modules than slots', 'prices in 9 modules', d => {
    carrier(d, 'smc_820gh_tnr2').pricing.modules[0].count = 9;
  }],
  ['a system with an unknown kind', 'must be one of', d => {
    carrier(d, 'dgx2').kind = 'server';
  }],
  ['a frontier model split without a source', 'without saying where the split came from', d => {
    const m = d.openModels.find(x => x.id === 'deepseek_v4_pro_0813');
    m.params.mtp = 1e10;
    delete m.params.split;
  }],
  ['a lookup precision with no lookup table', 'precision but no lookup table', d => {
    const m = d.openModels.find(x => x.id === 'deepseek_v4_pro_0813');
    Object.assign(m.params, { lookupBits: 8, split: 'x' });
  }],
  ['an MTP inclusion flag with no MTP size', 'not how big it is', d => {
    const m = d.openModels.find(x => x.id === 'deepseek_v4_pro_0813');
    delete m.params.mtp;
    Object.assign(m.params, { mtpInTotal: true, split: 'x' });
  }],
  ['lookup tables that leave nothing for the GPUs', 'leaves nothing of its total', d => {
    const m = d.openModels.find(x => x.id === 'deepseek_v4_pro_0813');
    Object.assign(m.params, { lookup: m.params.total, lookupBits: 8, split: 'x' });
  }],
  ['routed experts counted with no source', 'params.routedSplit', d => {
    delete d.openModels.find(x => x.id === 'kimi_k31_pro').params.routedSplit;
  }],
  ['routed experts without what stays on the GPUs', 'without the other', d => {
    delete d.openModels.find(x => x.id === 'kimi_k31_pro').params.nonRouted;
  }],
  ['bytes read a step that come to under one bit a weight', 'bits for each of the', d => {
    line(d, 'l_dcs_flashnext_1cat_t1_mtp3').quant.readPerToken.bytes = 1e8;
  }],
  ['bytes read a step with no source', 'source', d => {
    delete line(d, 'l_dcs_flashnext_1cat_t1_mtp3').quant.readPerToken.source;
  }],
  ['a host platform measured above its theoretical bandwidth', 'is above its theoretical', d => {
    d.hosts.find(h => h.id === 'epyc_7003').measured.GBs = 250;
  }],
  ['a host platform with no quote', 'quote', d => {
    delete d.hosts[0].quote;
  }],
  ['two host platforms with one id', 'duplicate id', d => {
    d.hosts[1].id = d.hosts[0].id;
  }],
  ['host memory on a board carrier', 'not a system', d => {
    carrier(d, 'aom_sxmv').host = { cpu: 'x', chassis: 'x', source: 'x', memory: { type: 'DDR4', channels: 8, mts: 3200, sockets: 1, source: 'x' } };
  }],
  ['a drive with no measured QD1 latency', 'latencyUs', d => {
    delete d.drives[0].randomRead.latencyUs;
  }],
  ['a measured latency with no quote', 'quote', d => {
    delete d.drives[0].randomRead.measured.quote;
  }],
  ['a drive whose peak is slower than one read at a time', 'below what one read at a time gives', d => {
    d.drives[0].randomRead.peakIops = 10000;
  }],
  ['two drives with one id', 'duplicate id', d => {
    d.drives[1].id = d.drives[0].id;
  }],
  ['an open model scored on an undeclared index', 'which meta.qualityIndexes does not declare', d => {
    d.openModels[0].scores[0].index = 'lmarena';
  }],
  ['an open model scored on a newer index version than declared', 'newer than the declared version', d => {
    const sc = d.openModels[0].scores[0];
    sc.version = d.meta.qualityIndexes.find(q => q.id === sc.index).version + 1;
  }],
  ['the same variant scored twice', 'repeats', d => {
    d.openModels[0].scores.push({ ...d.openModels[0].scores[0] });
  }],
  ['more active parameters than total', 'more active parameters', d => {
    d.openModels[0].params.active = d.openModels[0].params.total * 2;
  }],
  ['open models with no quality index declared', 'need meta.qualityIndexes', d => {
    delete d.meta.qualityIndexes;
  }],
  ['two quality indexes marked default', 'more than one index as the default', d => {
    for (const q of d.meta.qualityIndexes) q.default = true;
  }],
  ['two quality indexes with one id', 'repeats an index id', d => {
    d.meta.qualityIndexes[1].id = d.meta.qualityIndexes[0].id;
  }],
  ['an anchored index without its anchors', 'needs the two models that fix it', d => {
    d.meta.qualityIndexes.find(q => q.scale.kind === 'anchored').scale.anchors = [];
  }],
  ['a points index with no range', 'needs min below max', d => {
    delete d.meta.qualityIndexes.find(q => q.scale.kind === 'points').scale.max;
  }],
  ['a quality index with an unknown scale kind', 'must be one of', d => {
    d.meta.qualityIndexes[0].scale.kind = 'percent';
  }],
  ['an open model sized without a source', 'missing required property "source"', d => {
    delete d.openModels[0].params.source;
  }],
  ['a rig source that is not a link', 'does not match', d => {
    candidate(d, 'c_mi100x4').sources = ['somewhere on a forum'];
  }],
  ['a negative peer bandwidth', 'must be > 0', d => {
    candidate(d, 'c_mi100x4').rig.interconnect.peakP2pGBsPerGpu = -1;
  }],
  ['a candidate rig pointing at a unit that does not exist', 'unknown unit', d => {
    candidate(d, 'c_mi100x4').rig.units[0].unit = 'nosuchcard';
  }],
  ['the old platforms collection coming back', 'unknown property', d => {
    d.platforms = [];
  }],
  ['a format state no source supports', 'no source supports it', d => {
    for (const s of arch(d, 'ampere').sources) s.supports = (s.supports ?? []).filter(x => x !== 'fp8:absent');
  }],
  ['a size hint on a named model', 'gives modelParams for a named model', d => {
    line(d, R).modelParams = { total: 32e9 };
  }],
];

// Edits that must be ACCEPTED. A validator that rejects legitimate data is as
// obstructive as one that lets bad data through, and these are the cases most
// likely to get over-tightened by accident.
const ACCEPTED = [
  ['a warm and a cold first token on one line', null, d => {
    line(d, L).results.push(
      { metric: 'ttft', depth: 100000, streams: 1, basis: 'per-stream', value: 0.8, confidence: 'm', cache: 'hit', newTokens: 20 },
      { metric: 'ttft', depth: 100000, streams: 1, basis: 'per-stream', value: 60, confidence: 'm', cache: 'miss', newTokens: null, newTokensNote: 'the whole conversation, about 100k tokens' },
    );
    line(d, L).reuse = { extension: 'reused', rollback: 'untested', toolsChange: 'recomputed', offload: 'untested' };
  }],
  ['a reference unit nothing uses', null, d => {
    d.units.push({ ...clone().units.find(u => u.id === 'a100_80'), id: 'reference_card' });
  }],
  ['a unit with no price', null, d => {
    delete unit(d, 'rtx_5090').pricing;
  }],
  ['a frontier model with a sourced split', null, d => {
    const m = d.openModels.find(x => x.id === 'kimi_k31_pro');
    Object.assign(m.params, { mtp: 0, split: 'safetensors headers' });
  }],
  ['a system priced without its modules', null, d => {
    delete carrier(d, 'smc_820gh_tnr2').pricing.modules;
  }],
  ['a system with no CPU of its own and no host memory', null, d => {
    delete carrier(d, 'hls1').host.memoryGB;
  }],
  ['a device carrying only a name', 'names no chip generation', d => {
    d.units.push({ id: 'blank_card', label: 'Unknown Accelerator' });
  }],
  ['a card overriding its generation, with a note', null, d => {
    const u = unit(d, 'rtx_4090');
    u.formatOverrides = { fp4: 'native' };
    u.note = 'test fixture';
  }],
  ['an unnamed model with only its size', null, d => {
    line(d, R).model = null;
    line(d, R).modelNote = 'The source says only "a 32B".';
    line(d, R).modelParams = { total: 32e9 };
  }],
  ['a generation marked unknown with no supporting source', null, d => {
    const a = arch(d, 'ampere');
    a.formats.fp8 = 'unknown';
    for (const s of a.sources) s.supports = (s.supports ?? []).filter(x => x !== 'fp8:absent');
  }],
  ['a line from a source that did not name its model', null, d => {
    line(d, R).model = null;
    line(d, R).modelNote = 'The source says only "a 32B".';
  }],
  ['a named model the calculator has no shape for, linked to openModels', null, d => {
    line(d, R).model = null;
    line(d, R).modelNote = 'The calculator has no shape for it.';
    line(d, R).openModel = d.openModels.find(m => !MODELS[m.id]).id;
  }],
  ['a multi-card line that does not say how it split', 'without saying how the model was split', d => {
    line(d, R).rig.units[0].count = 2;
  }],
  ['a first-party line with no digest', 'pins no digest', d => {
    delete line(d, L).provenance.digest;
  }],
  ['a point deeper than the pool', 'is more than the', d => {
    line(d, L).results.push({ metric: 'decode', depth: 500000, streams: 1, basis: 'per-stream', value: 10, confidence: 'm' });
  }],
  ['a first-party measurement the maintainer did not personally see', null, d => {
    line(d, L).provenance.attestation = 'reported';
  }],
  ['a bridge that costs nothing because it ships with the cards', null, d => {
    const ic = candidate(d, 'c_max1100x2').rig.interconnect;
    ic.costUsd = 0;
    delete ic.costHighUsd;
  }],
  ['an unreproduced issue report that says so', null, d => {
    line(d, L).provenance = { kind: 'issue-report', attestation: 'reported', source: 'https://example.invalid/issues/1', reproduced: false };
  }],
];

let passed = 0;
const failures = [];

// The unmodified file must pass, or every negative result below is meaningless.
try {
  execFileSync('node', [path.join(root, 'tools/validate.mjs')], { stdio: 'pipe' });
  passed++;
} catch (e) {
  failures.push(`baseline: the real data file does not validate\n${e.stderr}`);
}

for (const [name, expect, mutate] of CASES) {
  const doc = clone();
  mutate(doc);
  const file = path.join(tmp, `${name.replace(/\W+/g, '-')}.json`);
  fs.writeFileSync(file, JSON.stringify(doc, null, 2));

  let out = '';
  let exitCode = 0;
  try {
    execFileSync('node', [path.join(root, 'tools/validate.mjs'), file], { stdio: 'pipe' });
  } catch (e) {
    exitCode = e.status;
    out = String(e.stderr);
  }

  if (exitCode === 0) failures.push(`"${name}" was accepted but should have been rejected`);
  else if (!out.includes(expect)) {
    failures.push(`"${name}" was rejected, but not for the right reason (wanted "${expect}"):\n${out.trim()}`);
  } else passed++;
}

for (const [name, expectWarning, mutate] of ACCEPTED) {
  const doc = clone();
  mutate(doc);
  const file = path.join(tmp, `ok-${name.replace(/\W+/g, '-')}.json`);
  fs.writeFileSync(file, JSON.stringify(doc, null, 2));

  // spawnSync rather than execFileSync: warnings go to stderr on an otherwise
  // successful run, and we need both streams from one invocation.
  const run = spawnSync('node', [path.join(root, 'tools/validate.mjs'), file], { encoding: 'utf8' });

  if (run.status !== 0) {
    failures.push(`"${name}" should have been accepted but was rejected:\n${run.stderr}`);
  } else if (expectWarning && !run.stderr.includes(expectWarning)) {
    failures.push(`"${name}" was accepted but did not warn about "${expectWarning}"`);
  } else passed++;
}

fs.rmSync(tmp, { recursive: true, force: true });

if (failures.length) {
  console.error(`✗ validator tests — ${failures.length} failed, ${passed} passed:\n`);
  for (const f of failures) console.error(`  ${f}\n`);
  process.exit(1);
}
console.log(
  `✓ validator tests — ${passed} passed ` +
    `(1 baseline + ${CASES.length} rejections + ${ACCEPTED.length} acceptances)`
);
