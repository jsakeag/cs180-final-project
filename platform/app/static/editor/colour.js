// The Colour panel of /make: a colour look (photofilter.py's, through look.js), applied after the face lens and
// before the effect layers, as the server does (bundle.py). It can copy a reference photo's look (the photo is
// read in the browser and only its colour statistics are kept), start from a CS180 look or a preset, and has
// Filter Studio's sliders. The result goes in the bundle's "look" slot as a photofilter-1 look.
import * as Look from './look.js';

const SKIP = new Set(['grain', 'vignette']);           // the editor has layers for these (presets add them)
const KEYS = Object.keys(Look.DEFAULTS).filter(k => !SKIP.has(k));
const MATCH_KEYS = Look.MATCH_SLIDERS.map(s => s[0]);
const TABLE = 33;                                       // look table size while editing (33^3, as a .cube LUT)
const FINE_TABLE = 65;                                  // ...and once the sliders stop (sharp looks need it)
const FINE_MS = 150;
const REFIT_MS = 1000;                                  // webcam: refit the look to the picture this often
const SECTIONS = Look.SLIDERS
  .filter(([name]) => name !== 'Overall')
  .map(([name, items]) => [name === 'Detail & effects' ? 'Detail' : name, items.filter(i => !SKIP.has(i[0]))])
  .filter(([, items]) => items.length);
const STRENGTH = ['strength', 'Overall', 0, 100, 'How much of the whole colour change to apply.'];
// A stand-in reference for looks with no matched photo (sliders only): matching is then off (strength 0).
const NEUTRAL_STATS = Look.referenceStats(Look.sampleImage(64, 64));

function defaults() { return Object.fromEntries(KEYS.map(k => [k, Look.DEFAULTS[k]])); }
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k in e) e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids);
  return e;
}
const round = v => Math.round(v * 1e6) / 1e6;
const roundAll = v => Array.isArray(v) ? v.map(roundAll)
  : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, roundAll(x)]))
  : typeof v === 'number' ? round(v) : v;

export class Colour {
  // renderer: StackRenderer. onChange(save): something changed (save = the user changed it, so keep the draft).
  // ensureLayer(type, params): add a layer of that type, or update the first one (presets' grain / vignette).
  constructor({renderer, onChange, ensureLayer}) {
    Object.assign(this, {renderer, onChange, ensureLayer});
    this.p = defaults();
    this.match = null;            // the reference being matched: {name, kind: 'look' | 'photo', stats}
    this.extras = null;           // a CS180 look's tonal zones / HSL (no sliders for those), or null
    this.looks = [];              // CS180 looks from /api/looks
    this.source = null;           // what's shown (img / video / canvas), for fitting the look to it
    this.model = null;
    this.lastFit = 0;
    this.ui = {sliders: {}, sections: []};
    this.preset = null;
  }

  async init() {
    try { this.looks = await (await fetch('/api/looks')).json(); } catch { this.looks = []; }
    this.build();
    this.sync();
  }

  get neutral() {
    return !this.match && !this.extras && KEYS.every(k => MATCH_KEYS.includes(k) || this.p[k] === Look.DEFAULTS[k]);
  }
  params() { return {...this.p, grain: 0, vignette: 0}; }
  fitted() {                       // what look.js takes: the fitted match (or nothing) plus the extras
    const model = this.match ? this.model : null;
    return this.extras ? {...(model || {}), extras: this.extras} : model;
  }

  // ---- the picture being edited ----------------------------------------------------------------
  // The look is fitted to the picture on screen (the server fits it to each test photo the same way).
  setSource(src, {force = true} = {}) {
    this.source = src;
    if (!this.match) return;
    const now = performance.now();
    if (!force && now - this.lastFit < REFIT_MS) return;
    this.lastFit = now;
    this.refit(false);
  }
  pixels() {
    const s = this.source;
    if (!s) return null;
    const w = s.videoWidth || s.naturalWidth || s.width, h = s.videoHeight || s.naturalHeight || s.height;
    if (!w || !h) return null;
    const k = Math.min(1, Look.FIT_EDGE / Math.max(w, h));
    const c = this.fitCanvas || (this.fitCanvas = document.createElement('canvas'));
    c.width = Math.max(1, Math.round(w * k)); c.height = Math.max(1, Math.round(h * k));
    const ctx = c.getContext('2d', {willReadFrequently: true});
    ctx.drawImage(s, 0, 0, c.width, c.height);
    return ctx.getImageData(0, 0, c.width, c.height).data;
  }
  refit(save = true) {
    const px = this.match && this.pixels();
    this.model = px ? Look.fitModel(px, this.match.stats) : null;
    this.update(save);
  }

  // Re-bake the look for the renderer, then redraw.
  // A 33^3 table bakes in ~10 ms, so it follows the sliders; a 65^3 one (~60 ms) replaces it once they stop, except
  // on the webcam, which refits every second.
  update(save = true) {
    clearTimeout(this.fineTimer);
    const stage = this.neutral ? null : Look.lookStage(this.params(), this.fitted(), TABLE);
    this.renderer.setLook(stage);
    this.onChange(save);
    if (stage && !(this.source instanceof HTMLVideoElement)) this.fineTimer = setTimeout(() => this.refine(), FINE_MS);
  }
  refine() {
    clearTimeout(this.fineTimer);
    if (this.neutral) return;
    this.renderer.setLook(Look.lookStage(this.params(), this.fitted(), FINE_TABLE));
    this.onChange(false);
  }

  // ---- panel -----------------------------------------------------------------------------------
  build() {
    const $ = s => document.querySelector(s);
    this.ui.pick = $('#look-pick');
    this.ui.pick.onchange = () => this.pick(this.ui.pick.value);
    $('#look-photo').onchange = e => { this.copyPhoto(e.target.files[0]); e.target.value = ''; };
    $('#colour-reset').onclick = () => { this.fromJSON(null); this.update(); };
    const ms = $('#match-sliders');
    for (const s of Look.MATCH_SLIDERS) ms.append(this.row(...s));
    const chips = $('#colour-presets');
    this.ui.chips = Object.keys(Look.PRESETS).map(name => {
      const b = el('button', {type: 'button', title: `Start from the “${name}” preset`,
                              onclick: () => this.applyPreset(name)}, name === 'Original' ? 'No preset' : name);
      chips.append(b);
      return [name, b];
    });
    const host = $('#colour-sliders');
    for (const [name, items] of SECTIONS) {
      const mark = el('span', {className: 'changed'});
      const group = el('div', {className: 'ctl-group'}, ...items.map(i => this.row(...i)));
      host.append(el('details', {}, el('summary', {}, name, mark), group));
      this.ui.sections.push({keys: items.map(i => i[0]), mark});
    }
    host.append(el('div', {className: 'ctl-group'}, this.row(...STRENGTH)));
  }

  row(key, label, lo, hi, hint) {
    const out = el('output', {});
    const input = el('input', {type: 'range', min: lo, max: hi, step: 1, value: this.p[key],
      oninput: e => { this.p[key] = Number(e.target.value); this.preset = null; this.syncRow(key); this.syncMarks();
                      this.update(); }});
    const row = el('label', {className: 'ctl', title: hint}, el('span', {}, label), input, out);
    row.addEventListener('dblclick', e => {                 // double-click a name: reset that slider
      if (e.target.tagName === 'SPAN') { this.p[key] = Look.DEFAULTS[key]; this.syncRow(key); this.syncMarks(); this.update(); }
    });
    this.ui.sliders[key] = {input, out, lo};
    return row;
  }
  syncRow(key) {
    const s = this.ui.sliders[key], v = this.p[key];
    if (!s) return;
    s.input.value = v;
    if (Look.HUE_KEYS.includes(key)) {
      s.out.className = 'hue'; s.out.value = '';
      s.out.style.background = Look.rgbToHex(Look.hueToRgb(v));
    } else {
      s.out.value = key === 'strength' || MATCH_KEYS.includes(key) ? `${v}%` : s.lo < 0 && v > 0 ? `+${v}` : `${v}`;
    }
  }
  syncMarks() {
    for (const s of this.ui.sections) {
      s.mark.textContent = s.keys.some(k => this.p[k] !== Look.DEFAULTS[k]) ? '• changed' : '';
    }
    for (const [name, b] of this.ui.chips) b.classList.toggle('on', name === this.preset);
  }
  sync() {
    if (!this.ui.pick) return;
    for (const k of KEYS) this.syncRow(k);
    this.syncMarks();
    const m = this.match;
    const opts = [el('option', {value: ''}, 'None')];
    if (this.looks.length) {
      opts.push(el('optgroup', {label: 'CS180 looks'},
        ...this.looks.map(l => el('option', {value: `look:${l.name}`}, l.name))));
    }
    if (m && m.kind === 'photo') opts.push(el('option', {value: 'current'}, `Photo: ${m.name}`));
    opts.push(el('option', {value: 'photo'}, 'Match a Look: pick a photo…'));
    this.ui.pick.replaceChildren(...opts);
    this.ui.pick.value = !m ? '' : m.kind === 'look' ? `look:${m.name}` : 'current';
    document.querySelector('#match-sliders').hidden = !m;
    const note = document.querySelector('#look-note');
    note.hidden = !m;
    note.textContent = !m ? '' : m.kind === 'photo'
      ? `Matching the look of “${m.name}”. Adjust Look amount, Copy light and Copy colors to taste. Only its colour statistics are kept: the photo isn’t uploaded.`
      : `The CS180 “${m.name}” look, fitted to the picture you’re editing.`;
  }

  pick(v) {
    if (v === 'photo') { this.sync(); document.querySelector('#look-photo').click(); return; }
    if (v === 'current') return;
    if (!v) { this.match = null; this.extras = null; }
    else {
      const look = this.looks.find(l => `look:${l.name}` === v);
      if (!look) return;
      this.match = {name: look.name, kind: 'look', stats: look.stats.global};
      this.extras = Look.lookExtras(look);
    }
    this.sync();
    this.refit();
  }

  async copyPhoto(file) {
    if (!file) return;
    const img = new Image();
    img.src = URL.createObjectURL(file);
    try { await img.decode(); } catch { URL.revokeObjectURL(img.src); return; }
    const k = Math.min(1, Look.FIT_EDGE / Math.max(img.naturalWidth, img.naturalHeight));
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(img.naturalWidth * k)); c.height = Math.max(1, Math.round(img.naturalHeight * k));
    const ctx = c.getContext('2d', {willReadFrequently: true});
    ctx.drawImage(img, 0, 0, c.width, c.height);
    URL.revokeObjectURL(img.src);
    const stats = Look.referenceStats(ctx.getImageData(0, 0, c.width, c.height).data);
    this.match = {name: file.name.replace(/\.[^.]+$/, '').slice(0, 50), kind: 'photo', stats};
    this.extras = null;
    this.sync();
    this.refit();
  }

  applyPreset(name) {
    const pr = Look.PRESETS[name];
    for (const k of KEYS) if (!MATCH_KEYS.includes(k)) this.p[k] = pr[k];
    // Filter Studio's grain and vignette become effect layers (layers.py), roughly the same strength.
    if (pr.grain) this.ensureLayer('grain', {amount: round(.1 * pr.grain / 100), size: 1.5, mono: true});
    if (pr.vignette) this.ensureLayer('vignette', {amount: round(.6 * pr.vignette / 100), radius: .25, softness: .6,
                                                   color: '#000000'});
    this.preset = name;
    this.sync();
    this.update();
  }

  // ---- saving: drafts, the bundle's look, LUTs, "Try it" -------------------------------------------
  toJSON() { return {p: this.p, match: this.match, extras: this.extras}; }
  fromJSON(d) {
    this.p = defaults();
    for (const k of KEYS) if (Number.isFinite(d?.p?.[k])) this.p[k] = d.p[k];
    const m = d?.match;
    this.match = m && m.stats && m.stats.light_q
      ? {name: String(m.name || 'look').slice(0, 60), kind: m.kind === 'look' ? 'look' : 'photo', stats: m.stats} : null;
    this.extras = d?.extras && (d.extras.zones || d.extras.hsl) ? d.extras : null;
    this.model = null;
    this.preset = null;
    this.sync();
    this.refit(false);
  }

  // The bundle's "look": a photofilter-1 look (what make_filter.py writes, minus the source path), or null.
  bundleLook() {
    if (this.neutral) return null;
    const controls = roundAll(Look.toControls(this.params(), this.extras));
    if (!this.match) controls.strength = 0;                // sliders only: no reference to match
    const look = {format: 'photofilter-1', name: (this.match?.name || 'colour').slice(0, 60),
                  stats: {global: roundAll(this.match ? this.match.stats : NEUTRAL_STATS)}, controls};
    if (this.extras?.hsl) look.hsl = this.extras.hsl;
    return look;
  }
  fromBundleLook(look) {
    if (!look) { this.fromJSON(null); return; }
    const {settings, stats, extras, name} = Look.fromProjectLook(look);
    const p = Object.fromEntries(KEYS.map(k => [k, settings[k]]));
    let match = null;
    if ((look.controls?.strength ?? .85) > 0) {
      const builtin = this.looks.find(l => l.name === name);
      const same = builtin && JSON.stringify(roundAll(builtin.stats.global.light_q)) === JSON.stringify(roundAll(stats.light_q));
      match = {name, kind: same ? 'look' : 'photo', stats};
    } else {
      for (const k of MATCH_KEYS) p[k] = Look.DEFAULTS[k];  // sliders only
    }
    this.fromJSON({p, match, extras});
  }

  exportLut(title) {
    if (this.neutral) return 'Nothing to export: the colour is unchanged.';
    const name = (title || this.match?.name || 'colour').replace(/[^\w.-]+/g, '_').slice(0, 50) || 'colour';
    const text = Look.cubeText(name, this.params(), this.fitted());
    const a = el('a', {href: URL.createObjectURL(new Blob([text], {type: 'text/plain'})), download: `${name}.cube`});
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    const notes = ['Exported the colour part as a .cube LUT (layers and the face lens aren’t in it)'];
    if (this.p.clarity || this.p.texture) notes.push('clarity and fine detail can’t be stored in a LUT');
    if (this.match) notes.push('the matched look is fitted to this picture, so it suits similar lighting best');
    return notes.join('; ') + '.';
  }
}
