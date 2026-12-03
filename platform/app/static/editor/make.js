// /make: the filter editor (face lens, colour look, effect layers). Builds the same bundle JSON as
// filters/submit.py; the server validates it and renders the official previews with Python. This page only previews.
import {StackRenderer, MODES, DEFAULTS} from './render.js';
import {loadRegions} from './facemask.js';
import {Camera, detectFace} from './camera.js';
import {loadMesh, mesh, newLens, drag as lensDrag, faceScale, lensJSON, lensFrom, isIdentity} from './lens.js';
import {loadPaint, paintInfo, frameToUV, stroke} from './paint.js';
import {Colour} from './colour.js';

const MODE_NAMES = {normal: 'Normal', multiply: 'Multiply', screen: 'Screen', overlay: 'Overlay',
  soft_light: 'Soft Light', hard_light: 'Hard Light', color_dodge: 'Color Dodge', color_burn: 'Color Burn',
  darken: 'Darken', lighten: 'Lighten', difference: 'Difference'};
const TYPES = {
  glow: {label: 'Glow', blend: 'screen', params: [['radius', 'Size', 0, .1, .001], ['threshold', 'Threshold', 0, 1, .01],
                                                  ['intensity', 'Intensity', 0, 3, .05]]},
  blur: {label: 'Blur', blend: 'normal', opacity: .5, params: [['radius', 'Size', 0, .05, .0005]]},
  mono: {label: 'Black & white', blend: 'normal', params: []},
  grain: {label: 'Film grain', blend: 'overlay', params: [['amount', 'Amount', 0, .4, .005], ['size', 'Grain size', 1, 8, .1]]},
  vignette: {label: 'Vignette', blend: 'multiply', params: [['amount', 'Amount', 0, 1, .01], ['radius', 'Starts at', 0, 1.2, .01],
                                                            ['softness', 'Softness', 0, 1.5, .01]]},
  solid: {label: 'Colour wash', blend: 'soft_light', opacity: .4, params: []},
  gradient: {label: 'Gradient', blend: 'overlay', opacity: .5, params: [['angle', 'Angle', -180, 180, 1]]},
  image: {label: 'Texture image', blend: 'screen', params: []},
  paint: {label: 'Face paint', blend: 'normal', params: []},
};
const MAX_LAYERS = 12;
const MASK_REGIONS = {face: 'Whole face', skin: 'Skin', lips: 'Lips', mouth: 'Mouth (opening)', eyes: 'Eyes',
  left_eye: 'Left eye', right_eye: 'Right eye', irises: 'Irises', brows: 'Eyebrows', nose: 'Nose',
  background: 'Background (not the face)'};
const DRAFT = 'fotd-draft-v1';

const $ = s => document.querySelector(s);
const canvas = $('#preview');
const overlay = $('#overlay');
const status = $('#status');
let renderer;
try { renderer = new StackRenderer(canvas); }
catch (e) { status.textContent = `This browser can't run the editor: ${e.message}`; throw e; }

const state = {title: '', layers: [], lens: null};
let before = false, queued = false;
let face = null;                 // landmarks of what's shown (webcam or test portrait), or null
let shown = null;                // the same after the lens (what's on screen)
let camera = null, frame = 0, frozen = false;   // webcam: a render loop runs instead of draw()
let editing = false, brush = .15, dragging = null, hover = null, mouse = null;
const lensUndo = [];
const PICK_PX = 18;              // screen pixels: how close a press must be to a mesh point

function frameOnce() {
  shown = renderer.render(state.layers, {before, face, lens: state.lens, seed: camera ? frame : 1});
  drawOverlay();
}
function draw() {
  if (queued || camera) return;
  queued = true;
  requestAnimationFrame(() => { queued = false; frameOnce(); });
}
function live() {
  if (!camera || !camera.video) return;
  if (!frozen) {
    renderer.setPhoto(camera.video); face = camera.face(); frame++;
    colourPanel.setSource(camera.video, {force: false});   // refits a matched look about once a second
  }
  frameOnce();
  $('#facestatus').textContent = face ? '' : 'No face found';
  requestAnimationFrame(live);
}
function changed() { saveDraft(); draw(); }
// The Colour panel (colour.js): its look is drawn by the renderer between the lens and the layers.
const colourPanel = new Colour({renderer, onChange: save => { if (save) saveDraft(); draw(); }, ensureLayer});
function ensureLayer(type, params) {          // presets' grain / vignette: update the first such layer or add one
  let L = state.layers.find(x => x.type === type);
  if (!L) {
    if (state.layers.length >= MAX_LAYERS) return;
    L = newLayer(type);
    state.layers.push(L);
  }
  Object.assign(L, params, {visible: true});
  rebuild();
}
// Read-only hook for the browser tests (tests/e2e_editor.py): where the face mesh is on screen.
window.__editor = {shown: () => shown, lens: () => state.lens && lensJSON(state.lens),
                   colour: () => colourPanel, bundle: () => bundle(), ready: () => ready, history: () => hist};
let ready = false;

function newLayer(type) {
  const t = TYPES[type];
  const L = {type, blend: t.blend, opacity: t.opacity ?? 1, visible: true};
  for (const [k, v] of Object.entries(DEFAULTS[type])) L[k] = Array.isArray(v) ? [...v] : v;
  return L;
}

// ---- sources: the webcam (default) or a photo from your device; both stay in the browser --------
// (The site's test photos only appear after you submit: the server renders your filter on them.)
async function loadOwnPhoto(file) {
  if (!file) return;
  stopCamera();
  status.textContent = 'Finding the face…';
  const img = new Image();
  img.src = URL.createObjectURL(file);
  await img.decode();
  renderer.setPhoto(img);
  colourPanel.setSource(img);
  try { face = await detectFace(img); } catch { face = null; }
  status.textContent = '';
  $('#facestatus').textContent = face ? '' : 'No face found (face lenses and masks need one)';
  draw();
}
$('#own-photo').onchange = e => { loadOwnPhoto(e.target.files[0]); e.target.value = ''; };
$('#match-look').onclick = () => colourPanel.pick('photo');      // opens the file picker for a reference photo

const camBtn = $('#webcam');
async function startCamera() {
  camBtn.disabled = true;
  status.textContent = 'Starting the camera and face tracking… (it stays on your device)';
  try {
    const c = new Camera();
    await c.start();
    camera = c; frozen = false;
    camBtn.classList.add('on');
    canvas.classList.add('mirror'); overlay.classList.add('mirror');
    status.textContent = '';
    updateLensUI();
    live();
    return true;
  } catch (e) {
    status.textContent = (e.name === 'NotAllowedError' ? 'Camera access is blocked. Allow it in your browser, or '
      : `No camera found (${e.message}). `) + 'Use a photo from your device to preview: it stays on your device.';
    return false;
  } finally { camBtn.disabled = false; }
}
function stopCamera() {
  if (!camera) return;
  camera.stop(); camera = null; frozen = false;
  camBtn.classList.remove('on');
  canvas.classList.remove('mirror'); overlay.classList.remove('mirror');
  $('#facestatus').textContent = '';
  updateLensUI();
}
camBtn.onclick = () => (camera ? null : startCamera());
// Compare: hold the button (or Space) to see the original
const hold = $('#hold');
function compare(on) { if (before === on) return; before = on; hold.classList.toggle('held', on); draw(); }
hold.addEventListener('pointerdown', e => { e.preventDefault(); compare(true); });
['pointerup', 'pointerleave', 'pointercancel'].forEach(e => hold.addEventListener(e, () => compare(false)));
window.addEventListener('blur', () => compare(false));
const typing = t => t.closest?.('input:not([type]), input[type=text], textarea, select');
document.addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && !e.altKey && (e.key === 'z' || e.key === 'Z') && !typing(e.target)) {
    e.preventDefault(); if (e.shiftKey) redo(); else undo();
  } else if (e.ctrlKey && e.key === 'y' && !typing(e.target)) {
    e.preventDefault(); redo();
  } else if (e.code === 'Space' && !typing(e.target)) {
    e.preventDefault(); if (!e.repeat) compare(true);       // never "click" a focused button with Space
  }
});
document.addEventListener('keyup', e => { if (e.code === 'Space' && !typing(e.target)) { e.preventDefault(); compare(false); } });

// ---- face lens: presets + dragging the mesh -----------------------------------------------
const PRESET_LABELS = {none: 'None', big_eyes: 'Big eyes', slim: 'Slim', smile: 'Smile', tiny_mouth: 'Tiny mouth',
  alien: 'Alien', long_face: 'Long face'};
const presetSel = $('#lens-preset');
presetSel.onchange = () => {
  lensUndo.push({name: state.lens.name, ops: state.lens.ops, offsets: state.lens.offsets.slice()});
  const keep = state.lens.offsets;
  state.lens = newLens(presetSel.value);
  state.lens.offsets = keep;                       // your own drags stay; the preset's moves change
  changed(); updateLensUI();
};
$('#edit-mesh').onclick = () => { editing = !editing; hover = null; if (editing) setPainting(null); updateLensUI(); draw(); };
$('#freeze').onclick = () => { frozen = !frozen; updateLensUI(); };
$('#lens-undo').onclick = () => {
  const u = lensUndo.pop();
  if (u) { Object.assign(state.lens, u); changed(); }
  updateLensUI();
};
$('#mesh-reset').onclick = () => {                  // the whole lens: preset and drags
  lensUndo.push({name: state.lens.name, ops: state.lens.ops, offsets: state.lens.offsets.slice()});
  state.lens = newLens('none');
  changed(); updateLensUI();
};
$('#lens-reset').onclick = () => {
  lensUndo.push({name: state.lens.name, ops: state.lens.ops, offsets: state.lens.offsets.slice()});
  state.lens.offsets = new Float32Array(state.lens.offsets.length);
  changed(); updateLensUI();
};
$('#brush').oninput = e => { brush = parseFloat(e.target.value); $('#brush-out').value = brush.toFixed(2); drawOverlay(); };

function updateLensUI() {
  if (!state.lens) return;
  presetSel.value = state.lens.name in PRESET_LABELS ? state.lens.name : 'none';
  $('#edit-mesh').classList.toggle('on', editing);
  $('#edit-mesh').textContent = editing ? 'Done editing' : 'Edit the mesh';
  $('#mesh-tools').hidden = !editing;
  $('#freeze').hidden = !camera;
  $('#freeze').textContent = frozen ? 'Unfreeze' : 'Freeze frame';
  $('#lens-undo').disabled = !lensUndo.length;
  $('#mesh-reset').hidden = isIdentity(state.lens);
  canvas.classList.toggle('editing', editing);
}

// Screen position -> image pixel (the preview is letterboxed by object-fit and mirrored for the webcam)
function toImage(e) {
  const r = canvas.getBoundingClientRect(), w = canvas.width, h = canvas.height;
  const s = Math.min(r.width / w, r.height / h);
  let x = (e.clientX - r.left - (r.width - w * s) / 2) / s;
  const y = (e.clientY - r.top - (r.height - h * s) / 2) / s;
  if (camera) x = w - x;
  return {x: x - .5, y: y - .5, s};
}
function nearest(p) {
  if (!shown) return null;
  let best = null, bd = PICK_PX / p.s;
  shown.forEach(([x, y], i) => { const d = Math.hypot(x - p.x, y - p.y); if (d < bd) { bd = d; best = i; } });
  return best;
}
// ---- face paint: strokes go into the layer's flat-face texture (paint.js) -------------------
let painting = null;            // the paint layer being painted on, or null
let strokeUV = null;            // last texture point while the button is down
const paintUndo = [];

function paintCanvas(L) {
  if (!L._canvas) {
    const info = paintInfo();
    L._canvas = document.createElement('canvas');
    L._canvas.width = info.tex_w; L._canvas.height = info.tex_h;
    L._ctx = L._canvas.getContext('2d', {willReadFrequently: true});
    L._data = L._ctx.getImageData(0, 0, info.tex_w, info.tex_h);
    L._version = (L._version || 0) + 1;
    L._paint = L._paint || {color: '#d6336c', brush: .05, erase: false};
  }
  return L._canvas;
}
async function paintFromPNG(L, b64) {
  paintCanvas(L);
  const img = new Image();
  img.src = 'data:image/png;base64,' + b64;
  await img.decode();
  L._ctx.clearRect(0, 0, L._canvas.width, L._canvas.height);
  L._ctx.drawImage(img, 0, 0, L._canvas.width, L._canvas.height);
  L._data = L._ctx.getImageData(0, 0, L._canvas.width, L._canvas.height);
  L._b64 = b64; L._version++;
  draw();
}
function paintAt(p) {
  const L = painting, info = paintInfo();
  const uv = shown && frameToUV(shown, mesh().groups.oval, [p.x, p.y]);
  if (!uv) { strokeUV = null; return; }
  const from = strokeUV || uv, r = L._paint.brush * info.px_per_unit;
  const rgb = [1, 3, 5].map(i => parseInt(L._paint.color.slice(i, i + 2), 16) / 255);
  stroke(L._data, from, uv, r, rgb, L._paint.erase);
  const x0 = Math.max(0, Math.floor(Math.min(from[0], uv[0]) - r - 2)), y0 = Math.max(0, Math.floor(Math.min(from[1], uv[1]) - r - 2));
  const x1 = Math.ceil(Math.max(from[0], uv[0]) + r + 2), y1 = Math.ceil(Math.max(from[1], uv[1]) + r + 2);
  L._ctx.putImageData(L._data, 0, 0, x0, y0, x1 - x0, y1 - y0);
  L._version++;
  strokeUV = uv;
  draw();
}
function setPainting(L) {
  painting = L;
  if (L) { editing = false; hover = null; updateLensUI(); }
  canvas.classList.toggle('editing', !!L || editing);
  document.querySelectorAll('.paint-toggle').forEach(b => {
    const on = b.closest('.layer')?.dataset.index == state.layers.indexOf(L) && !!L;
    b.classList.toggle('on', on); b.textContent = on ? 'Done painting' : 'Paint on the face';
  });
  drawOverlay();
}

canvas.addEventListener('pointerdown', e => {
  if (painting && face) {
    paintUndo.push({L: painting, data: new ImageData(new Uint8ClampedArray(painting._data.data), painting._data.width)});
    if (paintUndo.length > 10) paintUndo.shift();
    strokeUV = null;
    dragging = 'paint';
    canvas.setPointerCapture(e.pointerId);
    paintAt(toImage(e));
    return;
  }
  if (!editing || !face) return;
  const p = toImage(e), i = nearest(p);
  if (i === null) return;
  lensUndo.push({name: state.lens.name, ops: state.lens.ops, offsets: state.lens.offsets.slice()});
  if (lensUndo.length > 50) lensUndo.shift();
  dragging = {i, last: p};
  canvas.setPointerCapture(e.pointerId);
  updateLensUI();
});
canvas.addEventListener('pointermove', e => {
  if (painting) {
    mouse = toImage(e);
    if (dragging === 'paint') paintAt(mouse); else if (!camera) drawOverlay();
    return;
  }
  if (!editing) return;
  const p = toImage(e);
  mouse = p;
  if (dragging && face) {
    lensDrag(state.lens, face, dragging.i, [p.x - dragging.last.x, p.y - dragging.last.y], brush);
    dragging.last = p;
    draw();
  } else { hover = nearest(p); if (!camera) drawOverlay(); }
});
const endDrag = () => {
  if (dragging === 'paint') { painting._b64 = painting._canvas.toDataURL('image/png').split(',')[1]; painting._painted = true; }
  if (dragging) { const lens = dragging !== 'paint'; dragging = null; strokeUV = null; saveDraft(); if (lens) updateLensUI(); }
};
canvas.addEventListener('pointerup', endDrag);
canvas.addEventListener('pointercancel', endDrag);
canvas.addEventListener('pointerleave', () => { hover = null; if (!camera) drawOverlay(); });

function drawOverlay() {
  const w = canvas.width, h = canvas.height;
  if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  const s = Math.max(w, h) / 900;                   // line widths that read at any size
  if (painting && mouse && shown && !before) {      // brush outline
    ctx.lineWidth = 1.5 * s;
    ctx.strokeStyle = painting._paint.erase ? '#fff' : painting._paint.color;
    ctx.beginPath(); ctx.arc(mouse.x + .5, mouse.y + .5, Math.max(painting._paint.brush * faceScale(shown), 2), 0, 2 * Math.PI); ctx.stroke();
    return;
  }
  if (!editing || !shown || before) return;
  const at = i => [shown[i][0] + .5, shown[i][1] + .5];
  ctx.lineWidth = s;
  ctx.strokeStyle = 'rgba(255,255,255,.28)';
  ctx.beginPath();
  for (const [a, b] of mesh().tesselation) { ctx.moveTo(...at(a)); ctx.lineTo(...at(b)); }
  ctx.stroke();
  ctx.strokeStyle = 'rgba(196,181,253,.85)';
  ctx.beginPath();
  for (const [a, b] of mesh().contours) { ctx.moveTo(...at(a)); ctx.lineTo(...at(b)); }
  ctx.stroke();
  ctx.fillStyle = 'rgba(255,255,255,.75)';
  for (let i = 0; i < shown.length; i++) { const [x, y] = at(i); ctx.fillRect(x - s, y - s, 2 * s, 2 * s); }
  const i = dragging ? dragging.i : hover;
  if (i !== null && i !== undefined) {
    const [x, y] = at(i);
    ctx.strokeStyle = ctx.fillStyle = '#a78bfa';
    ctx.lineWidth = 2 * s;
    ctx.beginPath(); ctx.arc(x, y, 5 * s, 0, 2 * Math.PI); ctx.fill();
    ctx.beginPath(); ctx.arc(x, y, Math.max(brush * faceScale(shown), 6 * s), 0, 2 * Math.PI); ctx.stroke();
  }
}

// ---- layer list ---------------------------------------------------------------------------
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k in e && k !== 'list') e[k] = v;
    else e.setAttribute(k, v);
  }
  for (const k of kids) e.append(k);
  return e;
}

function slider(L, key, label, lo, hi, step) {
  const out = el('output', {value: fmt(L[key])});
  const input = el('input', {type: 'range', min: lo, max: hi, step, value: L[key],
    oninput: e => { L[key] = parseFloat(e.target.value); out.value = fmt(L[key]); changed(); }});
  return el('label', {className: 'ctl'}, el('span', {}, label), input, out);
}
function fmt(v) { return Math.abs(v) >= 10 ? String(Math.round(v)) : Number(v).toFixed(2); }

function colour(L, get, set, label) {
  return el('label', {className: 'ctl colour'}, el('span', {}, label),
    el('input', {type: 'color', value: get(), oninput: e => { set(e.target.value); changed(); }}));
}

function card(L, i) {
  const n = state.layers.length;
  const head = el('div', {className: 'layer-head'},
    el('input', {type: 'checkbox', checked: L.visible !== false, title: 'Show / hide',
                 onchange: e => { L.visible = e.target.checked; changed(); }}),
    el('strong', {}, TYPES[L.type].label),
    el('span', {className: 'spacer'}),
    el('button', {className: 'icon', title: 'Move up', disabled: i === n - 1, onclick: () => move(i, 1)}, '↑'),
    el('button', {className: 'icon', title: 'Move down', disabled: i === 0, onclick: () => move(i, -1)}, '↓'),
    el('button', {className: 'icon', title: 'Remove', onclick: () => { state.layers.splice(i, 1); rebuild(); }}, '✕'));
  const modeSel = el('select', {onchange: e => { L.blend = e.target.value; changed(); }},
    ...MODES.map(m => el('option', {value: m, selected: m === L.blend}, MODE_NAMES[m])));
  const body = el('div', {className: 'layer-body'},
    el('label', {className: 'ctl'}, el('span', {}, 'Blend'), modeSel),
    slider(L, 'opacity', 'Opacity', 0, 1, .01),
    ...TYPES[L.type].params.map(p => slider(L, ...p)));
  if (L.type === 'grain')
    body.append(el('label', {className: 'ctl'}, el('span', {}, 'Colour grain'),
      el('input', {type: 'checkbox', checked: L.mono === false, onchange: e => { L.mono = !e.target.checked; changed(); }})));
  if (L.type === 'solid' || L.type === 'vignette')
    body.append(colour(L, () => L.color, v => { L.color = v; }, L.type === 'vignette' ? 'Edge colour' : 'Colour'));
  if (L.type === 'gradient') {
    const row = el('div', {className: 'ctl colours'}, el('span', {}, 'Colours'));
    L.colors.forEach((c, j) => row.append(el('input', {type: 'color', value: c,
      oninput: e => { L.colors[j] = e.target.value; changed(); }})));
    if (L.colors.length < 8) row.append(el('button', {className: 'icon', title: 'Add colour',
      onclick: () => { L.colors.push(L.colors.at(-1)); rebuild(); }}, '+'));
    if (L.colors.length > 2) row.append(el('button', {className: 'icon', title: 'Remove last colour',
      onclick: () => { L.colors.pop(); rebuild(); }}, '−'));
    body.append(row);
  }
  if (L.type !== 'paint') body.append(maskControls(L));
  if (L.type === 'paint') body.append(paintControls(L));
  if (L.type === 'image')
    body.append(el('label', {className: 'ctl'}, el('span', {}, L._b64 ? 'Replace' : 'Image'),
      el('input', {type: 'file', accept: 'image/*', onchange: e => loadTexture(L, e.target.files[0])})));
  return el('li', {className: 'layer', 'data-index': i}, head, body);
}

function paintControls(L) {
  paintCanvas(L);
  const P = L._paint;
  const on = painting === L;
  return el('div', {className: 'mask'},
    el('button', {className: 'button ghost small-btn paint-toggle' + (on ? ' on' : ''),
                  onclick: () => setPainting(painting === L ? null : L)}, on ? 'Done painting' : 'Paint on the face'),
    el('label', {className: 'ctl colour'}, el('span', {}, 'Colour'),
       el('input', {type: 'color', value: P.color, oninput: e => { P.color = e.target.value; P.erase = false; rebuildSoon(); }})),
    slider(P, 'brush', 'Brush', .01, .3, .005),
    el('label', {className: 'ctl'}, el('span', {}, 'Eraser'),
       el('input', {type: 'checkbox', checked: P.erase, onchange: e => { P.erase = e.target.checked; drawOverlay(); }})),
    el('div', {className: 'row'},
       el('button', {className: 'icon wide-icon', onclick: () => {
         const u = [...paintUndo].reverse().find(x => x.L === L);
         if (!u) return;
         paintUndo.splice(paintUndo.lastIndexOf(u), 1);
         L._data = u.data; L._ctx.putImageData(u.data, 0, 0); L._version++;
         L._b64 = L._canvas.toDataURL('image/png').split(',')[1]; changed();
       }}, 'Undo'),
       el('button', {className: 'icon wide-icon', onclick: () => {
         if (!confirm('Clear this paint layer?')) return;
         paintUndo.push({L, data: new ImageData(new Uint8ClampedArray(L._data.data), L._data.width)});
         L._ctx.clearRect(0, 0, L._canvas.width, L._canvas.height);
         L._data = L._ctx.getImageData(0, 0, L._canvas.width, L._canvas.height); L._version++;
         L._b64 = undefined; L._painted = false; changed();
       }}, 'Clear')));
}
function rebuildSoon() { drawOverlay(); }

function maskControls(L) {
  const wrap = el('div', {className: 'mask'});
  const sel = el('select', {onchange: e => {
      const v = e.target.value;
      L.mask = v ? {face: [v], feather: L.mask?.feather ?? .04, grow: L.mask?.grow ?? 0, invert: L.mask?.invert ?? false}
                 : undefined;
      if (!v) delete L.mask;
      rebuild();
    }},
    el('option', {value: ''}, 'Whole picture'),
    ...Object.entries(MASK_REGIONS).map(([k, label]) => el('option', {value: k, selected: L.mask?.face?.[0] === k}, label)));
  wrap.append(el('label', {className: 'ctl'}, el('span', {}, 'Apply to'), sel));
  if (L.mask) {
    wrap.append(slider(L.mask, 'feather', 'Soft edge', 0, .5, .005),
                slider(L.mask, 'grow', 'Grow', -.5, 1, .01),
                el('label', {className: 'ctl'}, el('span', {}, 'Invert'),
                   el('input', {type: 'checkbox', checked: !!L.mask.invert,
                                onchange: e => { L.mask.invert = e.target.checked; changed(); }})));
  }
  return wrap;
}

function move(i, d) {
  const j = i + d;
  [state.layers[i], state.layers[j]] = [state.layers[j], state.layers[i]];
  rebuild();
}

function rebuild() {
  if (painting && !state.layers.includes(painting)) setPainting(null);
  const list = $('#layers');
  list.replaceChildren(...state.layers.map((L, i) => card(L, i)).reverse());   // top layer first, as in Photoshop
  $('#empty').hidden = state.layers.length > 0;
  $('#add').disabled = state.layers.length >= MAX_LAYERS;
  changed();
}

$('#add').onchange = e => {
  if (e.target.value) { state.layers.push(newLayer(e.target.value)); e.target.value = ''; rebuild(); }
};

// Texture images: shrunk to <= 1024 px and re-encoded as PNG (the server accepts PNG up to 1.5 MB).
async function loadTexture(L, file) {
  if (!file) return;
  const bmp = await createImageBitmap(file);
  for (const edge of [1024, 768, 512]) {
    const s = Math.min(1, edge / Math.max(bmp.width, bmp.height));
    const c = document.createElement('canvas');
    c.width = Math.round(bmp.width * s); c.height = Math.round(bmp.height * s);
    c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
    const url = c.toDataURL('image/png');
    if (url.length < 1.9e6 || edge === 512) {
      L._b64 = url.split(',')[1];
      L._img = new Image();
      L._img.onload = draw;
      L._img.src = url;
      break;
    }
  }
  rebuild();
}

// ---- starters, drafts ---------------------------------------------------------------------
function load(stack) {
  state.layers = stack.layers.map(L => {
    const out = {...newLayer(L.type), ...JSON.parse(JSON.stringify(L))};
    if (out.mask) {                                       // 'lips' or {face: 'lips'} -> {face: ['lips'], ...}
      const m = typeof out.mask === 'string' ? {face: out.mask} : out.mask;
      out.mask = {face: [].concat(m.face), feather: m.feather ?? .04, grow: m.grow ?? 0, invert: !!m.invert};
    }
    if (out.type === 'paint') { delete out.mask; if (out._b64) paintFromPNG(out, out._b64); else paintCanvas(out); }
    else if (out._b64) { out._img = new Image(); out._img.onload = draw; out._img.src = 'data:image/png;base64,' + out._b64; }
    return out;
  });
  rebuild();
}
function saveDraft() {
  record();
  if (trying) return;                     // trying someone's filter never overwrites your own draft
  try {
    localStorage.setItem(DRAFT, JSON.stringify({title: state.title, layers: state.layers.map(clean(true)),
                                                lens: state.lens ? lensJSON(state.lens) : null,
                                                colour: colourPanel.toJSON()}));
  }
  catch { /* storage full (big textures): the draft just isn't kept */ }
}
function clean(keepImage) {
  return L => {
    const o = {};
    for (const [k, v] of Object.entries(L)) if (!k.startsWith('_') || (keepImage && k === '_b64')) o[k] = v;
    return o;
  };
}
// ---- undo / redo: the whole filter (title, layers, lens, colour) ------------------------------
// Every change saves the draft; a snapshot is kept once changes pause for a moment, so a slider drag or a
// paint stroke is one step.
const hist = {list: [], i: -1, timer: null, restoring: false};
const HIST_MAX = 60;
function snapshot() {
  return JSON.stringify({title: state.title, layers: state.layers.map(clean(true)),
                         lens: state.lens ? lensJSON(state.lens) : null, colour: colourPanel.toJSON()});
}
function record() {
  if (!ready || hist.restoring) return;
  clearTimeout(hist.timer);
  hist.timer = setTimeout(commit, 400);
}
function commit() {
  clearTimeout(hist.timer); hist.timer = null;
  const s = snapshot();
  if (s === hist.list[hist.i]) return;
  hist.list.splice(hist.i + 1);
  hist.list.push(s);
  if (hist.list.length > HIST_MAX) hist.list.shift();
  hist.i = hist.list.length - 1;
  updateHistoryUI();
}
function undo() { if (hist.timer) commit(); if (hist.i > 0) restore(hist.list[--hist.i]); }
function redo() { if (hist.timer) commit(); if (hist.i < hist.list.length - 1) restore(hist.list[++hist.i]); }
function restore(s) {
  const d = JSON.parse(s);
  hist.restoring = true;
  try {
    editing = false; hover = null; dragging = null; setPainting(null);
    state.title = d.title || ''; $('#title').value = state.title;
    state.lens = d.lens ? lensFrom(d.lens) : newLens('none');
    colourPanel.fromJSON(d.colour);
    load({layers: d.layers});
    updateLensUI();
  } finally { hist.restoring = false; }
  updateHistoryUI();
}
function updateHistoryUI() {
  $('#undo').disabled = hist.i <= 0 && !hist.timer;
  $('#redo').disabled = hist.i >= hist.list.length - 1;
}
$('#undo').onclick = undo;
$('#redo').onclick = redo;

// ---- Save Photo: the picture with the filter, full size ---------------------------------------
$('#save-photo').onclick = () => {
  if (!renderer.photo) { status.textContent = 'Open a photo or start the webcam first.'; return; }
  const was = before; before = false; frameOnce(); before = was;   // never save the "Compare" view
  const name = (state.title.trim() || 'my_filter').replace(/[^\w.-]+/g, '_').slice(0, 50);
  canvas.toBlob(blob => {
    if (!blob) { status.textContent = 'Sorry, the browser could not save that photo.'; return; }
    download(blob, `${name}.jpg`);
    status.textContent = `Saved ${name}.jpg to your downloads.`;
    if (before) draw();
  }, 'image/jpeg', .95);
};
function download(blob, file) {
  const a = el('a', {href: URL.createObjectURL(blob), download: file});
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

// ---- Recipes: the whole filter as a file (the same filter-bundle-1 JSON the site and submit.py use) ----
const menu = $('#recipes-menu'), menuBtn = $('#recipes-btn');
function openMenu(on) { menu.hidden = !on; menuBtn.setAttribute('aria-expanded', String(on)); }
menuBtn.onclick = e => { e.stopPropagation(); openMenu(menu.hidden); };
document.addEventListener('click', e => { if (!menu.hidden && !e.target.closest('.menu')) openMenu(false); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') openMenu(false); });
$('#save-recipe').onclick = () => {
  openMenu(false);
  const b = bundle();
  if (!b.stack && !b.lens && !b.look) { status.textContent = 'Nothing to save yet: add a look, a layer or a face lens.'; return; }
  const name = (b.title || 'my_filter').replace(/[^\w.-]+/g, '_').slice(0, 50);
  download(new Blob([JSON.stringify(b, null, 1)], {type: 'application/json'}), `${name}_recipe.json`);
  status.textContent = `Saved ${name}_recipe.json: load it here later (Recipes → Load), or submit it with submit.py.`;
};
$('#load-recipe').onclick = () => { openMenu(false); $('#recipe-file').click(); };
$('#recipe-file').onchange = async e => {
  const file = e.target.files[0]; e.target.value = '';
  if (!file) return;
  let d;
  try { d = JSON.parse(await file.text()); } catch { d = null; }
  if (d?.format === 'filter-bundle-1') { applyBundle(d); }
  else if (d?.format === 'photofilter-1') { colourPanel.fromBundleLook(d); saveDraft(); }     // a CS180 look file
  else if (d?.format === 'filter-studio-2' && d.settings) {                                  // a Filter Studio recipe
    const m = d.match;
    colourPanel.fromJSON({p: d.settings, extras: m?.extras || null,
                          match: m?.stats ? {name: m.name, kind: 'photo', stats: m.stats} : null});
    if (d.settings.grain) ensureLayer('grain', {amount: .1 * d.settings.grain / 100, size: 1.5, mono: true});
    if (d.settings.vignette) ensureLayer('vignette', {amount: .6 * d.settings.vignette / 100, radius: .25, softness: .6,
                                                      color: '#000000'});
    saveDraft();
  } else {
    status.textContent = `Couldn't load “${file.name}”: it isn't a recipe, a CS180 look or a Filter Studio recipe.`;
    return;
  }
  updateLensUI(); draw();
  status.textContent = `Loaded ${file.name}. Undo (⌘Z / Ctrl+Z) brings back what you had.`;
};

Promise.all([loadRegions(), loadMesh(), loadPaint(), colourPanel.init()]).then(() => fetch('/api/starters')).then(r => r.json()).then(async starters => {
  presetSel.replaceChildren(...Object.entries(PRESET_LABELS).map(([k, v]) => el('option', {value: k}, v)));
  const sel = $('#starter');
  for (const s of starters) sel.append(el('option', {value: s.name}, s.name));
  sel.onchange = () => {
    const s = starters.find(x => x.name === sel.value);
    if (s && (!state.layers.length || confirm('Replace your layers with this starter?'))) load(s);
    sel.value = '';
  };
  const tryId = new URLSearchParams(location.search).get('try');
  if (!(tryId && await loadSubmitted(tryId))) {
    const draft = JSON.parse(localStorage.getItem(DRAFT) || 'null');
    state.lens = draft?.lens ? lensFrom(draft.lens) : newLens('none');
    colourPanel.fromJSON(draft?.colour);
    // A new draft starts plain, so "Match a Look" shows the matched colours as they are; "Start from…" has the starters.
    if (draft && draft.layers) { state.title = draft.title || ''; $('#title').value = state.title; load(draft); }
    else load({layers: []});
  }
  updateLensUI();
  ready = true;
  commit();                                // undo's starting point
  // The webcam is the default view; the test photos are the fallback (and what the site renders on).
  await startCamera();                     // if it fails, the status line offers "Use a photo"
});
$('#title').oninput = e => { state.title = e.target.value; saveDraft(); };
$('#export-lut').onclick = () => { status.textContent = colourPanel.exportLut(state.title.trim()); };
$('#clear').onclick = () => { if (confirm('Remove all layers?')) { state.layers = []; rebuild(); } };

// ---- "Try it": someone's submitted filter, without touching your draft -----------------------
let trying = null;
async function loadSubmitted(id) {
  const r = await fetch(`/api/filters/${encodeURIComponent(id)}/bundle`);
  if (!r.ok) { status.textContent = "That filter isn't available."; return false; }
  const {maker, bundle: b} = await r.json();
  trying = {id, title: b.title, maker};
  applyBundle(b);
  $('#try-title').textContent = `“${b.title}” by ${maker}`;
  $('#try-banner').hidden = false;
  document.body.classList.add('trying');
  return true;
}
// A filter-bundle-1 (a submitted filter or a saved recipe) into the editor.
function applyBundle(b) {
  const layers = (b.stack?.layers || []).map(L => {
    const o = {...L};
    if (o.path?.startsWith('asset:')) { o._b64 = b.assets?.[o.path.slice(6)]; delete o.path; }
    return o;
  });
  state.lens = b.lens ? lensFrom(b.lens) : newLens('none');
  colourPanel.fromBundleLook(b.look);
  state.title = b.title || ''; $('#title').value = state.title;
  load({layers});                        // last: it saves the draft (and an undo step) with everything in place
}
$('#try-copy').onclick = () => {
  trying = null;
  state.title = `${state.title} (remix)`.slice(0, 60); $('#title').value = state.title;
  $('#try-banner').hidden = true;
  document.body.classList.remove('trying');
  history.replaceState(null, '', '/make');
  saveDraft();
};

// ---- submit -------------------------------------------------------------------------------
function bundle() {
  const assets = {};
  const layers = [];
  state.layers.forEach((L, i) => {
    if ((L.type === 'image' || L.type === 'paint') && !L._b64) return;   // no image / nothing painted yet: leave it out
    const o = clean(false)(L);
    if (L.type === 'image') { const name = `texture_${i}.png`; assets[name] = L._b64; o.path = `asset:${name}`; }
    if (L.type === 'paint') { const name = `paint_${i}.png`; assets[name] = L._b64; o.path = `asset:${name}`; }
    layers.push(o);
  });
  const title = state.title.trim();
  return {format: 'filter-bundle-1', title, look: colourPanel.bundleLook(),
          lens: isIdentity(state.lens) ? null : lensJSON(state.lens),
          stack: layers.length ? {format: 'layerstack-1', name: title.slice(0, 60) || 'stack', layers} : null, assets};
}

const submit = $('#submit');
if (submit) submit.onclick = async () => {
  const b = bundle();
  if (!b.title) { status.textContent = 'Give your filter a title.'; $('#title').focus(); return; }
  if (!b.stack && !b.lens && !b.look) { status.textContent = 'Add a colour look, a layer or a face lens first.'; return; }
  const nameInput = $('#maker-name');
  const name = nameInput ? nameInput.value.trim() : '';
  if (nameInput && name.length < 2) { status.textContent = 'Add your name (shown with your filter).'; nameInput.focus(); return; }
  submit.disabled = true;
  status.textContent = 'Rendering on all 30 test photos on the server… (up to half a minute)';
  try {
    const url = nameInput ? `/api/submissions?name=${encodeURIComponent(name)}` : '/api/submissions';
    const r = await fetch(url, {method: 'POST', headers: {'content-type': 'application/json'}, body: JSON.stringify(b)});
    const res = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(res.detail || `server said ${r.status}`);
    status.innerHTML = '';
    status.append('Submitted! ', el('a', {href: new URL(res.url).pathname}, 'See your filter →'));
    if (res.token) {                       // first submission: this browser is now signed in as res.name
      $('#name-row')?.remove();
      submit.textContent = `Submit as ${res.name}`;
      status.append(el('p', {className: 'small'}, 'To sign in on another device, keep this token: ',
                       el('code', {}, res.token)));
    }
  } catch (e) {
    status.textContent = `Couldn't submit: ${e.message}`;
  } finally {
    submit.disabled = false;
  }
};

