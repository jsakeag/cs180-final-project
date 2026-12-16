// Submitted filters drawn live in the browser, on your webcam or on a photo you pick: the feed and voting use it.
// Nothing leaves the device. One webcam, one face tracker and one WebGL renderer are shared by every view on the
// page; each frame the visible webcam views take turns on the renderer, and each copies the result to its own canvas.
import * as Look from './look.js';
import {StackRenderer} from './render.js';
import {loadRegions} from './facemask.js';
import {loadMesh, lensFrom} from './lens.js';
import {loadPaint, paintInfo} from './paint.js';
import {Camera, detectFace} from './camera.js';

const EDGE = 720;                 // pictures are drawn at up to this size (long edge)
const FIT_EDGE = 320;             // a matched look is fitted to the picture at this size...
const REFIT_MS = 1500;            // ...again this often on the webcam
const PER_FRAME = 3;              // webcam views drawn per animation frame (they take turns)
const KEYS = Object.keys(Look.DEFAULTS).filter(k => k !== 'grain' && k !== 'vignette');
const MATCH_KEYS = Look.MATCH_SLIDERS.map(s => s[0]);

let assets = null;
const init = () => (assets ||= Promise.all([loadRegions(), loadMesh(), loadPaint()]));

// ---- filters: a submitted bundle -> what the renderer takes ---------------------------------
const filters = new Map();        // id -> Promise<filter>
let starters = null;              // the editor's sample filters (/api/starters), for "starter:<name>" ids
export function filter(id) {
  if (!filters.has(id) && String(id).startsWith('starter:')) {
    const name = String(id).slice(8);
    starters ||= fetch('/api/starters').then(r => r.json());
    filters.set(id, starters.then(list => {
      const s = list.find(x => x.name === name);
      if (!s) throw new Error('No such sample.');
      return fromBundle({title: s.name, look: null, lens: null, stack: {layers: s.layers}, assets: {}});
    }));
  }
  if (!filters.has(id)) {
    filters.set(id, fetch(`/api/filters/${encodeURIComponent(id)}/bundle`)
      .then(r => { if (!r.ok) throw new Error('That filter isn’t available.'); return r.json(); })
      .then(({bundle}) => fromBundle(bundle)));
  }
  return filters.get(id);
}

async function fromBundle(b) {
  await init();
  const layers = [];
  for (const L0 of b.stack?.layers || []) {
    const L = {blend: 'normal', opacity: 1, visible: true, ...L0};
    const b64 = L.path?.startsWith('asset:') ? b.assets?.[L.path.slice(6)] : L._b64 || null;
    delete L.path; delete L._b64;
    if (L.type === 'image' || L.type === 'paint') {
      if (!b64) continue;
      const img = new Image();
      img.src = 'data:image/png;base64,' + b64;
      await img.decode();
      if (L.type === 'image') L._img = img;
      else {                                              // face paint: the flat-face texture, as the editor keeps it
        const info = paintInfo(), c = document.createElement('canvas');
        c.width = info.tex_w; c.height = info.tex_h;
        c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
        delete L.mask;
        Object.assign(L, {_canvas: c, _version: 1});
      }
    }
    layers.push(L);
  }
  let look = null;
  if (b.look) {                                           // as the editor's Colour panel reads a bundle's look
    const {settings, stats, extras} = Look.fromProjectLook(b.look);
    const p = Object.fromEntries(KEYS.map(k => [k, settings[k]]));
    const matched = (b.look.controls?.strength ?? .85) > 0;
    if (!matched) for (const k of MATCH_KEYS) p[k] = Look.DEFAULTS[k];
    const neutral = !matched && !extras && KEYS.every(k => MATCH_KEYS.includes(k) || p[k] === Look.DEFAULTS[k]);
    if (!neutral) look = {p: {...p, grain: 0, vignette: 0}, stats: matched ? stats : null, extras};
  }
  return {title: b.title, layers, lens: b.lens ? lensFrom(b.lens) : null, look};
}

// The look baked for one picture (a matched look is fitted to it) -> a renderer stage, or null.
function stage(f, pixels) {
  if (!f.look) return null;
  const model = f.look.stats && pixels ? Look.fitModel(pixels, f.look.stats) : null;
  return Look.lookStage(f.look.p, f.look.extras ? {...(model || {}), extras: f.look.extras} : model, 33);
}
function pixelsOf(src) {
  const w = src.width, h = src.height, k = Math.min(1, FIT_EDGE / Math.max(w, h));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(w * k)); c.height = Math.max(1, Math.round(h * k));
  const ctx = c.getContext('2d', {willReadFrequently: true});
  ctx.drawImage(src, 0, 0, c.width, c.height);
  return ctx.getImageData(0, 0, c.width, c.height).data;
}
function scaled(src, w, h) {                              // -> a canvas at most EDGE on its long edge, and the scale
  const k = Math.min(1, EDGE / Math.max(w, h));
  const c = document.createElement('canvas');
  c.width = Math.round(w * k); c.height = Math.round(h * k);
  c.getContext('2d').drawImage(src, 0, 0, c.width, c.height);
  return {canvas: c, k};
}

// A photo from the device -> {canvas, face, pixels}. Read here, never uploaded.
export async function readPhoto(file) {
  const bmp = await createImageBitmap(file);
  const {canvas} = scaled(bmp, bmp.width, bmp.height);
  let face = null;
  try { face = await detectFace(canvas); } catch { face = null; }
  return {canvas, face, pixels: pixelsOf(canvas)};
}

// ---- the page's views --------------------------------------------------------------------------
export class Live {
  constructor() {
    this.views = new Set();
    this.camera = null;
    this.frame = 0;
    this.turn = 0;
    this.onCamera = () => {};     // (on, error) the webcam started or stopped
    try { this.renderer = new StackRenderer(document.createElement('canvas')); }
    catch (e) { this.renderer = null; this.error = e.message; }
    this.seen = new IntersectionObserver(es => es.forEach(e => { e.target._view.visible = e.isIntersecting; }),
                                         {rootMargin: '200px'});
  }

  // canvas: where to draw. id: the filter. -> the view: set .before, or .usePhoto(photo) / .useWebcam().
  add(canvas, id) {
    const live = this;
    const fps = Number(canvas.dataset.fps) || 0;      // data-fps: draw this view at most this often (0 = every turn)
    const v = {canvas, id, f: null, before: false, photo: null, visible: false, stage: null, fitAt: 0, onFail: () => {},
               every: fps ? 1000 / fps : 0, drawnAt: 0, cam: true,   // cam: draw the webcam here
               setBefore(on) { v.before = on; if (v.photo) live.drawPhoto(v); },
               usePhoto(photo) { v.photo = photo; v.stage = null; live.drawPhoto(v); },
               useWebcam() { v.photo = null; v.stage = null; v.fitAt = 0; if (!live.camera || !v.cam) live.clear(v); },
               setFilter(newId) { v.id = newId; v.f = null; v.stage = null; v.fitAt = 0; live.load(v); }};
    canvas._view = v;
    this.views.add(v);
    this.seen.observe(canvas);
    this.load(v);
    return v;
  }
  load(v) {
    const id = v.id;
    if (id == null) return;
    filter(id).then(f => { if (v.id !== id) return; v.f = f; if (v.photo) this.drawPhoto(v); })
      .catch(() => { if (v.id === id) { v.failed = true; v.onFail(); } });
  }
  clear(v) { v.canvas.getContext('2d').clearRect(0, 0, v.canvas.width, v.canvas.height); }

  // Copy the renderer's picture to a view's canvas (mirrored on the webcam, like a mirror).
  blit(v, mirror) {
    const src = this.renderer.canvas, c = v.canvas;
    if (c.width !== src.width || c.height !== src.height) { c.width = src.width; c.height = src.height; }
    const ctx = c.getContext('2d');
    ctx.save();
    if (mirror) { ctx.translate(c.width, 0); ctx.scale(-1, 1); }
    ctx.drawImage(src, 0, 0);
    ctx.restore();
  }

  drawPhoto(v) {
    if (!this.renderer || !v.photo || !v.f) return;
    const r = this.renderer, p = v.photo;
    r.setPhoto(p.canvas);
    this.photoOnRenderer = true;
    v.stage ||= stage(v.f, p.pixels);
    r.setLook(v.stage);
    r.render(v.f.layers, {before: v.before, face: p.face, lens: v.f.lens, seed: 1});
    this.blit(v, false);
  }

  async startCamera() {
    if (this.camera || !this.renderer) return;
    const cam = new Camera();
    try { await cam.start(); }
    catch (e) { this.onCamera(false, e); throw e; }
    this.camera = cam;
    this.grab = document.createElement('canvas');
    this.onCamera(true);
    requestAnimationFrame(() => this.tick());
  }
  stopCamera() {
    if (!this.camera) return;
    this.camera.stop();
    this.camera = null;
    for (const v of this.views) if (!v.photo) this.clear(v);
    this.onCamera(false);
  }

  tick() {
    if (!this.camera?.video) return;
    const t0 = performance.now();
    const due = [...this.views].filter(v => v.visible && v.cam && !v.photo && v.f && t0 - v.drawnAt >= v.every);
    if (due.length) {
      const video = this.camera.video, w = video.videoWidth, h = video.videoHeight, k = Math.min(1, EDGE / Math.max(w, h));
      const g = this.grab;
      if (g.width !== Math.round(w * k)) { g.width = Math.round(w * k); g.height = Math.round(h * k); }
      g.getContext('2d').drawImage(video, 0, 0, g.width, g.height);
      const face = this.camera.face()?.map(([x, y]) => [x * k, y * k]) || null;
      const r = this.renderer;
      r.setPhoto(g);
      this.frame++;
      let pixels = null;
      const now = performance.now();
      for (let i = 0; i < Math.min(PER_FRAME, due.length); i++) {
        const v = due[(this.turn + i) % due.length];
        if (!v.stage || now - v.fitAt > REFIT_MS) {      // fit the look to the picture now and then
          if (v.f.look?.stats) pixels ||= pixelsOf(g);
          v.stage = stage(v.f, pixels);
          v.fitAt = now;
        }
        r.setLook(v.stage);
        r.render(v.f.layers, {before: v.before, face, lens: v.f.lens, seed: this.frame});
        this.blit(v, true);
        v.drawnAt = now;
      }
      this.turn = (this.turn + PER_FRAME) % due.length;
    }
    requestAnimationFrame(() => this.tick());
  }
}

// Start the webcam without asking only if this site may already use it (no prompt on page load otherwise).
export async function cameraAllowed() {
  try { return (await navigator.permissions.query({name: 'camera'})).state === 'granted'; }
  catch { return false; }
}
