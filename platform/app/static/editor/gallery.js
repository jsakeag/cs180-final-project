// The preset tiles in the layer cards (as Filter Studio's strip): every colour preset and CS180 look, and every
// face lens, drawn on the picture you're editing. Colour tiles are rendered with look.js on a small centre crop
// (exactly what the preview does, at thumbnail size); lens tiles with a second WebGL renderer on a crop around the face.
import * as Look from './look.js';
import {StackRenderer} from './render.js';
import {newLens} from './lens.js';

const PX = 168;                 // tiles are drawn at 2x for sharp screens
const REFRESH_MS = 250;         // colour changes: redraw the tiles once they pause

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
function canvasOf(w, h) { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; }

export class Gallery {
  // colour: the Colour panel. lenses: {name: label}. onLens(name): pick a lens preset. lensName(): the current one.
  constructor({colour, lenses, onLens, lensName}) {
    Object.assign(this, {colour, lenses, onLens, lensName});
    this.tiles = {preset: {}, look: {}, lens: {}};
    this.thumb = null;          // ImageData: the picture's centre crop, PX x PX
    this.lookModels = {};
    this.mirror = false;
    this.face = null;           // {crop: canvas, pts} for the lens tiles, or null
    this.timer = null;
    try { this.lensRenderer = new StackRenderer(canvasOf(PX, PX)); } catch { this.lensRenderer = null; }
  }

  build() {
    const tile = (group, name, label, title, onclick) => {
      const c = canvasOf(PX, PX);
      const b = el('button', {type: 'button', className: 'tile', title, onclick}, c, el('span', {}, label));
      this.tiles[group][name] = {b, ctx: c.getContext('2d')};
      return b;
    };
    document.querySelector('#preset-strip').replaceChildren(...Object.keys(Look.PRESETS).map(name =>
      tile('preset', name, name === 'Original' ? 'None' : name,
           name === 'Original' ? 'No look: back to the plain picture' : `Start from the “${name}” preset`,
           () => { if (name === 'Original' && this.colour.match) this.colour.pick(''); this.colour.applyPreset(name); })));
    document.querySelector('#look-strip').replaceChildren(...this.colour.looks.map(l =>
      tile('look', l.name, l.name.replace(/(^|\s)\S/g, c => c.toUpperCase()), `The CS180 “${l.name}” look, fitted to your picture (click again to remove it)`,
           () => this.colour.pick(this.isLook(l.name) ? '' : `look:${l.name}`))));
    document.querySelector('#look-group').hidden = !this.colour.looks.length;
    document.querySelector('#lens-strip').replaceChildren(...Object.entries(this.lenses).filter(([name]) => name !== 'none')
      .map(([name, label]) => tile('lens', name, label, `The “${label}” face shape`, () => this.onLens(name))));
    this.mark();
  }

  isLook(name) { const m = this.colour.match; return !!m && m.kind === 'look' && m.name === name; }

  // A new picture (a photo, or a webcam frame every couple of seconds), with its face landmarks or null.
  setSource(src, face, mirror) {
    const w = src.videoWidth || src.naturalWidth || src.width, h = src.videoHeight || src.naturalHeight || src.height;
    if (!w || !h) return;
    this.mirror = mirror;
    const s = Math.min(w, h), c = canvasOf(PX, PX), ctx = c.getContext('2d', {willReadFrequently: true});
    ctx.drawImage(src, (w - s) / 2, (h - s) / 2, s, s, 0, 0, PX, PX);
    this.thumb = ctx.getImageData(0, 0, PX, PX);
    const px = this.colour.pixels();
    this.lookModels = Object.fromEntries(this.colour.looks.map(l => [l.name, px ? Look.fitModel(px, l.stats.global) : null]));
    this.face = null;
    if (face && this.lensRenderer) {           // a square around the face, a bit bigger than it
      const xs = face.map(p => p[0]), ys = face.map(p => p[1]);
      const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
      const side = Math.min(w, h, 1.2 * Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)));
      const clamp = (v, hi) => Math.max(0, Math.min(hi - side, v));           // keep the square inside the picture
      const x0 = clamp(cx - side / 2, w), y0 = clamp(cy - side / 2, h), k = PX / side;
      const crop = canvasOf(PX, PX);
      crop.getContext('2d').drawImage(src, x0, y0, side, side, 0, 0, PX, PX);
      this.face = {crop, pts: face.map(p => [(p[0] - x0) * k, (p[1] - y0) * k])};
    }
    this.refresh();
    this.drawLenses();
  }

  // The colour changed: redraw the colour tiles once it settles, and mark the active ones now.
  colourChanged() {
    this.mark();
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.refresh(), REFRESH_MS);
  }

  put(t, pixels) {                             // RGBA at PX x PX -> a tile (mirrored like the preview on the webcam)
    const c = canvasOf(PX, PX);
    c.getContext('2d').putImageData(new ImageData(pixels, PX, PX), 0, 0);
    this.blit(t, c);
  }
  blit(t, c) {
    t.ctx.save();
    t.ctx.clearRect(0, 0, PX, PX);
    if (this.mirror) { t.ctx.translate(PX, 0); t.ctx.scale(-1, 1); }
    t.ctx.drawImage(c, 0, 0, PX, PX);
    t.ctx.restore();
  }

  refresh() {
    clearTimeout(this.timer);
    if (!this.thumb) return;
    const src = this.thumb.data, p = this.colour.params(), model = this.colour.fitted();
    const keep = Object.fromEntries(Look.MATCH_SLIDERS.map(([k]) => [k, p[k]]));
    for (const [name, t] of Object.entries(this.tiles.preset)) {   // each preset on top of the current match
      this.put(t, Look.render(src, PX, PX, {...Look.PRESETS[name], ...keep}, model));
    }
    for (const l of this.colour.looks) {                          // each look with the current sliders
      const t = this.tiles.look[l.name], extras = Look.lookExtras(l), m = this.lookModels[l.name];
      if (t) this.put(t, Look.render(src, PX, PX, p, extras ? {...(m || {}), extras} : m));
    }
  }

  drawLenses() {
    for (const [name, t] of Object.entries(this.tiles.lens)) {
      t.b.disabled = !this.face;
      t.b.title = this.face ? t.b.title.replace(' (needs a face in the picture)', '') :
        t.b.title.replace(/( \(needs a face in the picture\))?$/, ' (needs a face in the picture)');
      if (!this.face) { if (this.thumb) this.put(t, new Uint8ClampedArray(this.thumb.data)); continue; }
      const r = this.lensRenderer;
      r.setLook(null);
      r.setPhoto(this.face.crop);
      r.render([], {face: this.face.pts, lens: newLens(name)});
      this.blit(t, r.canvas);
    }
  }

  mark() {
    const c = this.colour, plain = !c.preset && !c.match && c.neutral;
    for (const [name, t] of Object.entries(this.tiles.preset)) t.b.classList.toggle('on', name === c.preset || (plain && name === 'Original'));
    for (const [name, t] of Object.entries(this.tiles.look)) t.b.classList.toggle('on', this.isLook(name));
    const lens = this.lensName();
    for (const [name, t] of Object.entries(this.tiles.lens)) t.b.classList.toggle('on', name === lens);
  }
}
