// /make: the filter editor (face lens, colour look, effect layers). Builds the same bundle JSON as
// filters/submit.py; the server validates it and renders the official previews with Python. This page only previews.
import {StackRenderer, MODES, DEFAULTS} from './render.js';
import {loadRegions} from './facemask.js';
import {Camera, detectFace} from './camera.js';
import {loadMesh, mesh, newLens, drag as lensDrag, stamp as lensStamp, faceScale, lensJSON, lensFrom, isIdentity} from './lens.js';
import {loadPaint, paintInfo, frameToUV, stroke} from './paint.js';
import {Colour, fill} from './colour.js';
import {Gallery} from './gallery.js';

const MODE_NAMES = {normal: 'Normal', multiply: 'Multiply', screen: 'Screen', overlay: 'Overlay',
  soft_light: 'Soft Light', hard_light: 'Hard Light', color_dodge: 'Color Dodge', color_burn: 'Color Burn',
  darken: 'Darken', lighten: 'Lighten', difference: 'Difference'};
const TYPES = {
  glow: {label: 'Glow', blend: 'screen', params: [['radius', 'Size', 0, .1, .001], ['threshold', 'Threshold', 0, 1, .01],
                                                  ['intensity', 'Intensity', 0, 3, .05]]},
  blur: {label: 'Blur', blend: 'normal', opacity: .5, params: [['radius', 'Size', 0, .05, .0005]]},
  mono: {label: 'Black & white', blend: 'normal', params: []},
  grain: {label: 'Grain', blend: 'overlay', params: [['amount', 'Amount', 0, .4, .005], ['size', 'Grain Size', 1, 8, .1]]},
  vignette: {label: 'Vignette', blend: 'multiply', params: [['amount', 'Amount', 0, 1, .01], ['radius', 'Starts At', 0, 1.2, .01],
                                                            ['softness', 'Softness', 0, 1.5, .01]]},
  solid: {label: 'Colour Wash', blend: 'soft_light', opacity: .4, params: []},
  gradient: {label: 'Gradient', blend: 'overlay', opacity: .5, params: [['angle', 'Angle', -180, 180, 1]]},
  image: {label: 'Texture Image', blend: 'screen', params: []},
  paint: {label: 'Face · Paint', blend: 'normal', params: []},
};
// Layer card icons: [svg body, colour class]
const ICON = {
  image: '<rect x="3.5" y="4.5" width="17" height="15" rx="2.5"/><circle cx="9" cy="10" r="1.8"/><path d="m4 17 5-4.5 4 3.5 3-2.5 4 3.5"/>',
  face: '<circle cx="12" cy="12" r="8.5"/><path d="M8.5 14.2c1.9 2 5.1 2 7 0"/><circle cx="9.3" cy="10" r=".6"/><circle cx="14.7" cy="10" r=".6"/>',
  spark: '<path d="M12 3.5 13.8 10.2 20.5 12 13.8 13.8 12 20.5 10.2 13.8 3.5 12 10.2 10.2Z"/>',
};
const LAYER_ICON = {paint: ['face', 'paint'], glow: ['spark', 'glow'], blur: ['spark', 'blur'], mono: ['spark', 'mono'],
  grain: ['spark', 'grain'], vignette: ['spark', 'vignette'], solid: ['spark', 'wash'], gradient: ['spark', 'wash'],
  image: ['image', 'texture']};
const MAX_LAYERS = 12;
const MAX_SHAPES = 6;             // face shapes
const MASK_REGIONS = {face: 'Whole Face', skin: 'Skin', lips: 'Lips', mouth: 'Mouth (Opening)', eyes: 'Eyes',
  left_eye: 'Left Eye', right_eye: 'Right Eye', irises: 'Irises', brows: 'Eyebrows', nose: 'Nose',
  background: 'Background (Not The Face)'};
const DRAFT = 'fotd-draft-v1';

const $ = s => document.querySelector(s);
const canvas = $('#preview');
const overlay = $('#overlay');
const status = $('#status');
let renderer;
try { renderer = new StackRenderer(canvas); }
catch (e) { status.textContent = `This browser can't run the editor: ${e.message}`; throw e; }

// Face shapes: any number of Face · Shape layers (state.shapes). The shape card edits one of them, the active one:
// state.lens / lensHidden / lensAmount are that shape's, and lensOn says it's in the list. Shapes add up (their
// moves are summed), so the posted filter carries them combined as one lens (mergedLens) and nothing else changes.
const blankShape = () => ({lens: newLens('none'), hidden: false, amount: 100});
const state = {title: '', layers: [], shapes: [], active: null};
Object.defineProperties(state, {
  lens: {get: () => state.active?.lens ?? null, set: v => { (state.active ||= blankShape()).lens = v; }},
  lensHidden: {get: () => !!state.active?.hidden, set: v => { (state.active ||= blankShape()).hidden = v; }},
  lensAmount: {get: () => state.active?.amount ?? 100, set: v => { (state.active ||= blankShape()).amount = v; }},
  lensOn: {get: () => state.shapes.includes(state.active), set: on => {
    const a = state.active ||= blankShape();
    if (on && !state.shapes.includes(a)) state.shapes.push(a);
    if (!on && state.shapes.includes(a)) {
      state.shapes.splice(state.shapes.indexOf(a), 1);
      state.active = state.shapes.at(-1) || blankShape();
    }
  }},
});
// Every visible shape, summed into one lens (lens.js adds up its ops' moves, so this is exact).
function mergedLens() {
  const on = state.shapes.filter(x => !x.hidden && !isIdentity(x.lens));
  if (!on.length) return null;
  if (on.length === 1) return on[0].lens;
  const L = newLens('none');
  L.name = 'combined';
  L.ops = on.flatMap(x => x.lens.ops);
  for (const x of on) x.lens.offsets.forEach((v, i) => { L.offsets[i] += v; });
  return L;
}
let openCard = 'image';          // the expanded layer card: 'image', 'lens' or an effect layer
let photoShown = false;          // a photo from the device is on screen (not the webcam)
let before = false, queued = false;
let face = null;                 // landmarks of what's shown (webcam or test portrait), or null
let shown = null;                // the same after the lens (what's on screen)
let camera = null, frame = 0, frozen = false;   // webcam: a render loop runs instead of draw()
let editing = false, brush = .15, dragging = null, hover = null, mouse = null;
let meshTool = 'push';        // Edit the mesh: push (drag points) or a bulge / pinch / swirl stamp where you click
const lensUndo = [];
const PICK_PX = 18;              // screen pixels: how close a press must be to a mesh point

function frameOnce() {
  shown = renderer.render(state.layers, {before, face, lens: mergedLens(), seed: camera ? frame : 1});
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
    if (gallery && performance.now() - galleryAt > 2000) { galleryAt = performance.now(); gallery.setSource(camera.video, camera.face(), true); }
  }
  frameOnce();
  setFaceStatus(face ? '' : 'No Face Found');
  requestAnimationFrame(live);
}
function changed() { saveDraft(); draw(); }
// The Colour panel (colour.js): its look is drawn by the renderer between the lens and the layers.
const colourPanel = new Colour({renderer, ensureLayer,
  onChange: save => { if (save) saveDraft(); draw(); gallery?.colourChanged(); updateImageCard(); },
  layers: {get: type => state.layers.find(x => x.type === type),
           remove: type => { const i = state.layers.findIndex(x => x.type === type); if (i >= 0) { state.layers.splice(i, 1); rebuild(); } }}});
let gallery = null;              // the preset gallery under the preview (gallery.js), once the looks are loaded
let galleryAt = 0;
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
// ---- dropdowns: each <select> gets a styled button and menu (the select stays, hidden, as the value) ------------------
// "Action" menus (+ Face layer, + Effect layer, Stack presets) always show their label; the others show the choice.
let openMenu = null;
function closeMenu() {
  if (!openMenu) return;
  openMenu.list.hidden = true; openMenu.btn.setAttribute('aria-expanded', 'false'); openMenu.wrap.classList.remove('open');
  openMenu = null;
}
document.addEventListener('pointerdown', e => { if (openMenu && !openMenu.wrap.contains(e.target)) closeMenu(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && openMenu) { const b = openMenu.btn; closeMenu(); b.focus(); } });
function dropdown(sel) {
  if (sel.dataset.dd) return;
  sel.dataset.dd = '1';
  const action = sel.classList.contains('add') || sel.id === 'stack-presets';
  const wrap = el('div', {className: 'dd' + (action ? ' action' : '')});
  sel.replaceWith(wrap);
  const btn = el('button', {type: 'button', className: 'dd-btn', 'aria-haspopup': 'listbox', 'aria-expanded': 'false',
                            'aria-label': sel.getAttribute('aria-label') || undefined, title: sel.title || undefined});
  const list = el('div', {className: 'dd-list', role: 'listbox', hidden: true});
  sel.hidden = true;
  wrap.append(sel, btn, list);
  const label = () => {
    const o = sel.selectedOptions[0];
    btn.textContent = action || !o ? sel.options[0].textContent : o.textContent;
    btn.disabled = sel.disabled;
  };
  const items = () => [...list.querySelectorAll('button:not(:disabled)')];
  const open = () => {
    closeMenu();
    list.replaceChildren(...[...sel.options].filter(o => !(action && o.value === '') && !o.hidden).map(o =>
      el('button', {type: 'button', role: 'option', className: 'dd-item' + (!action && o.selected ? ' on' : ''),
                    disabled: o.disabled, 'data-value': o.value, 'aria-selected': !action && o.selected,
                    onclick: () => {
                      closeMenu();
                      sel.value = o.value;
                      sel.dispatchEvent(new Event('change', {bubbles: true}));
                      label();
                    }}, o.textContent)));
    list.hidden = false; btn.setAttribute('aria-expanded', 'true'); wrap.classList.add('open');
    const r = btn.getBoundingClientRect();
    wrap.classList.toggle('up', r.bottom + list.offsetHeight + 8 > innerHeight && r.top > list.offsetHeight + 8);
    openMenu = {wrap, btn, list};
    (list.querySelector('.on:not(:disabled)') || items()[0])?.focus();
  };
  btn.onclick = e => { e.preventDefault(); e.stopPropagation(); openMenu?.wrap === wrap ? closeMenu() : open(); };
  btn.onkeydown = e => { if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); open(); } };
  list.onkeydown = e => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    e.preventDefault();
    const all = items(), i = all.indexOf(document.activeElement);
    all[(i + (e.key === 'ArrowDown' ? 1 : -1) + all.length) % all.length]?.focus();
  };
  sel.addEventListener('change', label);
  label();
  return wrap;
}
document.querySelectorAll('#add-face, #add-effect, #stack-presets').forEach(dropdown);

function setFaceStatus(text) { const f = $('#facestatus'); f.textContent = text; f.hidden = !text; }
// The picture's source: the header toggle, the badge on the preview and Freeze frame.
function updateSourceUI() {
  camBtn.classList.toggle('on', !!camera);
  $('#photo-btn').classList.toggle('on', !camera && photoShown);
  const badge = $('#source-badge');
  badge.hidden = !camera && !photoShown;
  badge.classList.toggle('live', !!camera);
  badge.querySelector('span').textContent = camera ? 'Live Webcam' : 'Your Photo';
  $('#freeze').hidden = !camera;
  $('#freeze').textContent = frozen ? 'Unfreeze' : 'Freeze Frame';
  $('#freeze').classList.toggle('held', frozen);
}
function updateImageCard() {
  $('#image-sub').textContent = colourPanel.summary();
  eye($('#image-eye'), !colourPanel.hidden);
  updateReset();
}
// "Reset all" is greyed out when there's nothing to reset: no layers, no face shape and a plain Image layer.
function updateReset() {
  $('#reset-all').disabled = !state.layers.length && !state.shapes.length && colourPanel.neutral && !colourPanel.match;
}
function eye(b, on) { b.classList.toggle('off', !on); b.setAttribute('aria-pressed', on); }
// "5 layers · 4 face" on the preview: the Image layer, the face shape and the effect layers; face = on the face.
function updateCount() {
  const n = 1 + state.shapes.length + state.layers.length;
  const onFace = state.shapes.length + state.layers.filter(L => L.type === 'paint' ||
    (L.mask && !L.mask.invert && !L.mask.face.includes('background'))).length;
  $('#layer-count').textContent = `${n} Layer${n === 1 ? '' : 's'}` + (onFace ? ` · ${onFace} Face` : '');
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
async function loadOwnPhoto(file) {
  if (!file) return;
  stopCamera();
  status.textContent = 'Finding the face…';
  const img = new Image();
  img.src = URL.createObjectURL(file);
  await img.decode();
  renderer.setPhoto(img);
  colourPanel.setSource(img);
  photoShown = true; updateSourceUI();
  try { face = await detectFace(img); } catch { face = null; }
  status.textContent = '';
  setFaceStatus(face ? '' : 'No face found (face shapes and masks need one)');
  gallery?.setSource(img, face, false);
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
    canvas.classList.add('mirror'); overlay.classList.add('mirror');
    status.textContent = '';
    updateSourceUI();
    updateLensUI();
    live();
    return true;
  } catch (e) {
    status.textContent = (e.name === 'NotAllowedError' ? 'Camera access is blocked. Allow it in your browser, or '
      : `No camera found (${e.message}). `) + 'Open Photo to use a photo from your device instead: it stays on your device.';
    return false;
  } finally { camBtn.disabled = false; }
}
function stopCamera() {
  if (!camera) return;
  camera.stop(); camera = null; frozen = false;
  canvas.classList.remove('mirror'); overlay.classList.remove('mirror');
  setFaceStatus('');
  updateSourceUI();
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
const PRESET_LABELS = {none: 'None', big_eyes: 'Big Eyes', slim: 'Slim', smile: 'Smile', tiny_mouth: 'Tiny Mouth',
  alien: 'Alien', long_face: 'Long Face', bubble_nose: 'Bubble Nose', pinched: 'Pinched Face', twisted: 'Twisted'};
function setLensPreset(name) {                     // from the Face · Shape card's tiles
  lensUndo.push({name: state.lens.name, ops: state.lens.ops, offsets: state.lens.offsets.slice()});
  const keep = state.lens.offsets;
  state.lens = newLens(name);
  state.lens.offsets = keep;                       // your own drags stay; the preset's moves change
  state.lensOn = true; state.lensHidden = false;
  scaleLens();
  changed(); updateLensUI();
};
// Amount: the preset's moves scaled (0-150%). Stored in the lens as plain ops, so the server needs nothing new.
function scaleLens() {
  const base = mesh().presets[state.lens.name];
  if (!base) return;                               // a custom lens ("Try it", old drafts): its ops stay as they are
  const k = state.lensAmount / 100, r = v => +(v * k).toFixed(5);
  state.lens.ops = base.map(op => {
    const o = JSON.parse(JSON.stringify(op));
    if ('amount' in o) o.amount = r(o.amount);
    if (o.by) o.by = o.by.map(r);
    return o;
  });
}
$('#lens-amount').oninput = e => {
  state.lensAmount = Number(e.target.value);
  scaleLens(); changed(); updateLensUI();
};
$('#lens-eye').onclick = e => { e.stopPropagation(); state.lensHidden = !state.lensHidden; changed(); updateLensUI(); };
$('#lens-remove').onclick = e => {
  e.stopPropagation();
  lensUndo.push({name: state.lens.name, ops: state.lens.ops, offsets: state.lens.offsets.slice()});
  state.lensOn = false;                            // drops this shape; the card shows the next one, if any
  editing = false; if (openCard === 'lens' && !state.shapes.length) openCard = 'image';
  changed(); updateLensUI(); updateCards();
};
$('#image-eye').onclick = e => { e.stopPropagation(); colourPanel.setHidden(!colourPanel.hidden); updateImageCard(); };
let showMesh = false;      // draw the face's points on the preview (the tools work either way)
$('#edit-mesh').onclick = () => { showMesh = !showMesh; updateLensUI(); draw(); };
$('#freeze').onclick = () => { frozen = !frozen; updateSourceUI(); };
$('#lens-undo').onclick = () => {
  const u = lensUndo.pop();
  if (u) { Object.assign(state.lens, u); changed(); }
  updateLensUI();
};
$('#mesh-reset').onclick = () => {                  // the whole lens: shape and edits
  lensUndo.push({name: state.lens.name, ops: state.lens.ops, offsets: state.lens.offsets.slice()});
  state.lens = newLens('none'); state.lensAmount = 100;
  changed(); updateLensUI();
};
document.querySelectorAll('#mesh-tool button').forEach(b => b.onclick = () => {
  meshTool = b.dataset.tool;
  document.querySelectorAll('#mesh-tool button').forEach(x => x.classList.toggle('on', x === b));
  updateLensUI();
});
$('#brush').oninput = e => { brush = parseFloat(e.target.value); $('#brush-out').value = brush.toFixed(2); fill(e.target); drawOverlay(); };

function updateLensUI() {
  if (!mesh()) return;
  state.active ||= blankShape();
  // The hand tools are live while the Face · Shape card is in the list and open (and no face paint is in progress).
  editing = state.lensOn && openCard === 'lens' && !painting;
  if (!isIdentity(state.lens)) state.lensOn = true;
  const preset = mesh().presets[state.lens.name] && state.lens.name !== 'none';
  const edited = state.lens.offsets.some(v => v !== 0);
  $('#lens-name').textContent = (state.lens.name === 'none' ? (edited ? 'Your Own Shape' : 'Pick A Shape')
    : (PRESET_LABELS[state.lens.name] || 'Custom') + (edited ? ' · edited' : '')) + (preset ? ` · ${state.lensAmount}%` : '');
  $('#lens-layer').hidden = !state.lensOn;
  const tabs = $('#shape-tabs');                    // one tab per face shape, when there's more than one
  tabs.hidden = state.shapes.length < 2;
  tabs.replaceChildren(...state.shapes.map((x, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = `Shape ${i + 1}` + (x.hidden ? ' (hidden)' : '');
    b.classList.toggle('on', x === state.active); b.setAttribute('aria-pressed', x === state.active);
    b.onclick = e => { e.stopPropagation(); state.active = x; lensUndo.length = 0; openCard = 'lens'; updateLensUI(); updateCards(); };
    return b;
  }));
  eye($('#lens-eye'), !state.lensHidden);
  $('#lens-amount').value = state.lensAmount; $('#lens-amount').disabled = !preset; fill($('#lens-amount'));
  $('#lens-amount-out').value = `${state.lensAmount}%`;
  $('#edit-mesh').classList.toggle('on', showMesh);
  $('#edit-mesh').setAttribute('aria-pressed', showMesh);
  $('#edit-mesh').textContent = showMesh ? 'Hide Mesh' : 'Show Mesh';
  $('#mesh-hint').textContent = !face ? 'No face found yet: open a photo or face the webcam.'
    : meshTool === 'push' ? 'Drag on the face in the preview; nearby points follow.'
    : `Click on the face in the preview to ${meshTool} it there; click again for more.`;
  $('#lens-undo').disabled = !lensUndo.length;
  $('#mesh-reset').disabled = isIdentity(state.lens);
  canvas.classList.toggle('editing', editing);
  gallery?.mark();
  updateCount(); updateReset();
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
  hover = null; updateLensUI();
  canvas.classList.toggle('editing', !!L || editing);
  document.querySelectorAll('.paint-toggle').forEach(b => {
    const on = b.closest('.layer')?.dataset.index == state.layers.indexOf(L) && !!L;
    b.classList.toggle('on', on); b.textContent = on ? 'Done Painting' : 'Paint On The Face';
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
  if (meshTool !== 'push') {                       // a stamp: one click, one bulge / pinch / swirl
    lensStamp(state.lens, face, [p.x, p.y], meshTool, brush);
    changed(); updateLensUI();
    return;
  }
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
  if (showMesh) {                                  // "Show mesh": the triangles, outlines and points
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
  }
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

function slider(L, key, label, lo, hi, step, after) {
  const show = v => (key === 'opacity' ? `${Math.round(v * 100)}%` : fmt(v));
  const out = el('output', {value: show(L[key])});
  const input = el('input', {type: 'range', min: lo, max: hi, step, value: L[key],
    oninput: e => { L[key] = parseFloat(e.target.value); out.value = show(L[key]); fill(input); changed(); after?.(); }});
  fill(input);
  return el('label', {className: 'ctl'}, el('span', {}, label), input, out);
}
function fmt(v) { return Math.abs(v) >= 10 ? String(Math.round(v)) : Number(v).toFixed(2); }

function colour(L, get, set, label) {
  return el('label', {className: 'ctl colour'}, el('span', {}, label),
    el('input', {type: 'color', value: get(), oninput: e => { set(e.target.value); changed(); }}));
}

function iconEl(kind, cls) {
  const s = el('span', {className: `licon ${cls}`, 'aria-hidden': 'true'});
  s.innerHTML = `<svg viewBox="0 0 24 24">${ICON[kind]}</svg>`;
  return s;
}
function layerTitle(L) {
  const t = TYPES[L.type].label;
  return L.type !== 'paint' && L.mask && !L.mask.invert && !L.mask.face.includes('background') ? `Face · ${t}` : t;
}
function layerSub(L) {
  const bits = [MODE_NAMES[L.blend] || L.blend, `${Math.round((L.opacity ?? 1) * 100)}%`];
  if (L.mask) bits.push((L.mask.invert ? 'not ' : '') + (MASK_REGIONS[L.mask.face[0]] || L.mask.face[0]).toLowerCase());
  if ((L.type === 'image' || L.type === 'paint') && !L._b64) bits.push(L.type === 'image' ? 'no image yet' : 'nothing painted yet');
  return bits.join(' · ');
}
function card(L, i) {
  const n = state.layers.length;
  const sub = el('small', {}, layerSub(L));
  const [kind, cls] = LAYER_ICON[L.type] || ['spark', 'glow'];
  const eyeBtn = el('button', {className: 'eye', title: 'Show / hide', 'aria-pressed': L.visible !== false,
    onclick: e => { e.stopPropagation(); L.visible = L.visible === false; eye(eyeBtn, L.visible); changed(); colourPanel.syncLayers(); }});
  eye(eyeBtn, L.visible !== false);
  const head = el('div', {className: 'layer-head'},
    el('span', {className: 'grip', title: 'Drag to reorder', draggable: 'true', 'aria-hidden': 'true'}),
    iconEl(kind, cls),
    el('span', {className: 'lname'}, el('strong', {}, layerTitle(L)), sub),
    eyeBtn,
    el('span', {className: 'updown'},
      el('button', {title: 'Move up', 'aria-label': 'Move up', disabled: i === n - 1, onclick: e => { e.stopPropagation(); move(i, 1); }}),
      el('button', {title: 'Move down', 'aria-label': 'Move down', disabled: i === 0, onclick: e => { e.stopPropagation(); move(i, -1); }})),
    el('button', {className: 'trash', title: 'Remove', 'aria-label': 'Remove',
                  onclick: e => { e.stopPropagation(); state.layers.splice(i, 1); rebuild(); }}));
  head.addEventListener('click', e => { if (!e.target.closest('button')) toggleCard(L); });
  const resub = () => { sub.textContent = layerSub(L); };
  const modeSel = el('select', {onchange: e => { L.blend = e.target.value; resub(); changed(); }},
    ...MODES.map(m => el('option', {value: m, selected: m === L.blend}, MODE_NAMES[m])));
  const body = el('div', {className: 'layer-body'},
    el('label', {className: 'ctl'}, el('span', {}, 'Blend'), modeSel),
    slider(L, 'opacity', 'Opacity', 0, 1, .01, resub),
    ...TYPES[L.type].params.map(p => slider(L, ...p, () => colourPanel.syncLayers())));
  if (L.type === 'grain')
    body.append(el('label', {className: 'ctl'}, el('span', {}, 'Colour Grain'),
      el('input', {type: 'checkbox', checked: L.mono === false, onchange: e => { L.mono = !e.target.checked; changed(); }})));
  if (L.type === 'solid' || L.type === 'vignette')
    body.append(colour(L, () => L.color, v => { L.color = v; }, L.type === 'vignette' ? 'Edge Colour' : 'Colour'));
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
  body.querySelectorAll('select').forEach(dropdown);
  if (L.type === 'paint') body.append(paintControls(L));
  if (L.type === 'image')
    body.append(el('label', {className: 'ctl'}, el('span', {}, L._b64 ? 'Replace' : 'Image'),
      el('input', {type: 'file', accept: 'image/*', onchange: e => loadTexture(L, e.target.files[0])})));
  const li = el('li', {className: 'layer' + (openCard === L ? ' open' : ''), 'data-index': i}, head, body);
  dragSetup(li, i);
  return li;
}

// ---- expanding cards (one at a time) and drag to reorder -------------------------------------------
function toggleCard(key) { openCard = openCard === key ? null : key; updateCards(); }
function updateCards() {
  $('#image-layer').classList.toggle('open', openCard === 'image');
  $('#lens-layer').classList.toggle('open', openCard === 'lens');
  document.querySelectorAll('#layers .layer').forEach(li =>
    li.classList.toggle('open', openCard === state.layers[Number(li.dataset.index)]));
  updateLensUI();                                  // the hand tools are live while Face · Shape is open
  drawOverlay();
}
document.querySelectorAll('#base-layers .layer-head').forEach(h =>
  h.addEventListener('click', e => { if (!e.target.closest('button')) toggleCard(h.dataset.open); }));
let dragFrom = null;
function dragSetup(li, i) {
  const grip = li.querySelector('.grip');
  grip.addEventListener('dragstart', e => {
    dragFrom = i; li.classList.add('dragging');
    e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData('text/plain', String(i));
    e.dataTransfer.setDragImage(li, 24, 24);
  });
  grip.addEventListener('dragend', () => { dragFrom = null; document.querySelectorAll('#layers .layer').forEach(x => x.classList.remove('dragging', 'drop-above', 'drop-below')); });
  li.addEventListener('dragover', e => {
    if (dragFrom === null) return;
    e.preventDefault();
    const r = li.getBoundingClientRect(), above = e.clientY < r.top + r.height / 2;
    li.classList.toggle('drop-above', above); li.classList.toggle('drop-below', !above);
  });
  li.addEventListener('dragleave', () => li.classList.remove('drop-above', 'drop-below'));
  li.addEventListener('drop', e => {
    e.preventDefault();
    if (dragFrom === null) return;
    const r = li.getBoundingClientRect(), above = e.clientY < r.top + r.height / 2;
    // The list shows the top layer first, so "above" in the list = higher in the stack.
    const [L] = state.layers.splice(dragFrom, 1);
    let to = i + (above ? 1 : 0);
    if (dragFrom < i) to -= 1;
    state.layers.splice(Math.max(0, Math.min(state.layers.length, to)), 0, L);
    dragFrom = null;
    rebuild();
  });
}

function paintControls(L) {
  paintCanvas(L);
  const P = L._paint;
  const on = painting === L;
  return el('div', {className: 'mask'},
    el('button', {className: 'button ghost small-btn paint-toggle' + (on ? ' on' : ''),
                  onclick: () => setPainting(painting === L ? null : L)}, on ? 'Done Painting' : 'Paint On The Face'),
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
    el('option', {value: ''}, 'Whole Picture'),
    ...Object.entries(MASK_REGIONS).map(([k, label]) => el('option', {value: k, selected: L.mask?.face?.[0] === k}, label)));
  wrap.append(el('label', {className: 'ctl'}, el('span', {}, 'Apply To'), sel));
  if (L.mask) {
    wrap.append(slider(L.mask, 'feather', 'Soft Edge', 0, .5, .005),
                slider(L.mask, 'grow', 'Grow', -.5, 1, .01),
                el('label', {className: 'ctl'}, el('span', {}, 'Invert'),
                   el('input', {type: 'checkbox', checked: !!L.mask.invert,
                                onchange: e => { L.mask.invert = e.target.checked; rebuild(); }})));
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
  if (openCard && typeof openCard === 'object' && !state.layers.includes(openCard)) openCard = null;
  list.replaceChildren(...state.layers.map((L, i) => card(L, i)).reverse());   // top layer first, as in Photoshop
  const full = state.layers.length >= MAX_LAYERS;
  for (const o of document.querySelectorAll('#add-face option, #add-effect option')) {
    if (o.value === 'lens') o.disabled = state.shapes.length >= MAX_SHAPES;
    else if (TYPES[o.value]) o.disabled = full;
  }
  updateReset();
  updateCards(); updateCount();
  colourPanel.syncLayers();
  changed();
}

let starters = [];
// "+ Face" and "+ Effect" add a layer; "Stack presets" loads a ready-made stack; "Reset" goes back to a plain Image layer.
function addLayer(e) {
  const v = e.target.value;
  e.target.value = '';
  if (!v) return;
  if (v === 'lens') {
    if (state.lensOn) { state.active = blankShape(); lensUndo.length = 0; }   // another face shape, on top of the others
    state.lensOn = true; state.lensHidden = false; openCard = 'lens';
    updateLensUI(); updateCards(); saveDraft(); commit();   // its own undo step, before a shape is picked
    $('#lens-layer').scrollIntoView({block: 'nearest', behavior: 'smooth'});
  } else if (TYPES[v] && state.layers.length < MAX_LAYERS) {
    const L = newLayer(v);
    state.layers.push(L); openCard = L; rebuild();
  }
}
$('#add-face').onchange = addLayer;
$('#add-effect').onchange = addLayer;
$('#stack-presets').onchange = e => {
  const s = starters.find(x => x.name === e.target.value);
  e.target.value = '';
  if (s && (!state.layers.length || confirm('Replace your effect layers with this stack?'))) load(s);
};
$('#reset-all').onclick = () => {
  if (!confirm('Remove every layer and reset the Image layer? (Undo brings it back.)')) return;
  commit();                                        // what's on screen now is the step Undo goes back to
  setPainting(null); editing = false;
  state.layers = [];
  state.shapes = []; state.active = null;
  colourPanel.fromJSON(null);
  openCard = 'image';
  updateLensUI(); updateImageCard(); colourPanel.update();
  rebuild();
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
  if (trying || leaving) return;                     // trying someone's filter never overwrites your own draft
  try {
    localStorage.setItem(DRAFT, snapshot());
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
                         shapes: state.shapes.map(x => ({lens: lensJSON(x.lens), hidden: x.hidden, amount: x.amount})),
                         active: state.shapes.indexOf(state.active), colour: colourPanel.toJSON()});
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
    lensState(d);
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

function lensState(d) {
  if (Array.isArray(d?.shapes)) {                  // this editor's drafts and undo steps
    state.shapes = d.shapes.map(x => ({lens: lensFrom(x.lens), hidden: !!x.hidden,
                                       amount: Number.isFinite(x.amount) ? x.amount : 100}));
    state.active = state.shapes[d.active] || state.shapes.at(-1) || null;
    return;
  }
  // one lens: a posted filter ("Try it"), a stack preset or an older draft
  state.shapes = []; state.active = null;
  const lens = d?.lens ? lensFrom(d.lens) : newLens('none');
  if (!!d?.lensOn || !isIdentity(lens)) {
    state.lens = lens;
    state.lensAmount = Number.isFinite(d?.lensAmount) ? d.lensAmount : 100;
    state.lensHidden = !!d?.lensHidden;
    state.lensOn = true;
  }
}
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

Promise.all([loadRegions(), loadMesh(), loadPaint(), colourPanel.init()]).then(() => fetch('/api/starters')).then(r => r.json()).then(async list => {
  gallery = new Gallery({colour: colourPanel, lenses: PRESET_LABELS, lensName: () => state.lens?.name,
                         onLens: setLensPreset});
  gallery.build();
  starters = list;
  const pretty = n => n.replace(/[_-]+/g, ' ').replace(/^./, c => c.toUpperCase());
  $('#stack-presets').append(...starters.map(s => el('option', {value: s.name}, pretty(s.name))));
  $('#stack-presets').closest('.dd').hidden = !starters.length;
  const tryId = new URLSearchParams(location.search).get('try');
  if (!(tryId && await loadSubmitted(tryId))) {
    let draft = null;
    // A request's answer starts from a blank filter; otherwise this browser's own unposted draft comes back.
    const answering = !!document.getElementById('answering');
    try { draft = answering ? null : JSON.parse(localStorage.getItem(DRAFT) || 'null'); } catch { /* no storage */ }
    lensState(draft);
    colourPanel.fromJSON(draft?.colour);
    // A new draft starts plain, so "Match a Look" shows the matched colours as they are; "Start from…" has the starters.
    if (draft && draft.layers) { state.title = draft.title || ''; $('#title').value = state.title; load(draft); }
    else load({layers: []});
  }
  updateLensUI(); updateImageCard(); updateSourceUI(); updateCards();
  ready = true;
  commit();                                // undo's starting point
  // The webcam is the default view; "Open Photo" is the fallback.
  await startCamera();                     // if it fails, the status line offers "Open Photo"
  window.__editor.cameraTried = true;
});
$('#title').oninput = e => { state.title = e.target.value; saveDraft(); };
$('#export-lut').onclick = () => { status.textContent = colourPanel.exportLut(state.title.trim()); };

// ---- "Try it": someone's submitted filter, without touching your draft -----------------------
let trying = null;
let leaving = false;          // just posted: the draft is cleared, keep it that way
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
// A filter-bundle-1 (a submitted filter, for "Try it") into the editor.
function applyBundle(b) {
  const layers = (b.stack?.layers || []).map(L => {
    const o = {...L};
    if (o.path?.startsWith('asset:')) { o._b64 = b.assets?.[o.path.slice(6)]; delete o.path; }
    return o;
  });
  lensState({lens: b.lens});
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
          lens: mergedLens() ? lensJSON(mergedLens()) : null,
          stack: layers.length ? {format: 'layerstack-1', name: title.slice(0, 60) || 'stack', layers} : null, assets};
}

const submit = $('#submit');
if (submit) submit.onclick = async () => {
  const b = bundle();
  if (!b.title) { status.textContent = 'Give your filter a name.'; $('#title').focus(); return; }
  if (!b.stack && !b.lens && !b.look) { status.textContent = 'Add a colour look, a layer or a face shape first.'; return; }
  const nameInput = $('#maker-name');
  const name = nameInput ? nameInput.value.trim() : '';
  if (nameInput && name.length < 2) { status.textContent = 'Add your name (shown with your filter).'; nameInput.focus(); return; }
  submit.disabled = true;
  status.textContent = 'Posting…';
  try {
    const q = new URLSearchParams();
    if (nameInput) q.set('name', name);
    const toRequest = document.querySelector('input[name=dest][value=request]')?.checked;   // "Answer A Request"
    const asked = toRequest && document.getElementById('request-pick')?.value;
    if (asked) q.set('request', asked);
    const url = '/api/submissions' + (q.size ? `?${q}` : '');
    const r = await fetch(url, {method: 'POST', headers: {'content-type': 'application/json'}, body: JSON.stringify(b)});
    const res = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(res.detail || `server said ${r.status}`);
    // Posted: back to the feed, at the new post. The feed says so once (and shows a first poster's upload token,
    // for filters/submit.py), from sessionStorage.
    try { localStorage.removeItem(DRAFT); } catch { /* no storage */ }   // posted: the next filter starts blank
    leaving = true;                                                        // and nothing re-saves this one on the way out
    try { sessionStorage.setItem('fotd-posted', JSON.stringify({id: res.id, title: b.title, token: res.token || null})); }
    catch { /* no storage: the feed just doesn't say so */ }
    const u = new URL(res.url);
    location.assign(u.pathname + u.hash);
  } catch (e) {
    status.textContent = `Couldn't submit: ${e.message}`;
    submit.disabled = false;
  }
};


// "Post It To": the request picker shows while "Answer A Request" is picked.
for (const r of document.querySelectorAll('input[name=dest]')) r.addEventListener('change', () => {
  const pick = document.getElementById('request-pick');
  if (pick) pick.hidden = !document.querySelector('input[name=dest][value=request]').checked;
});
