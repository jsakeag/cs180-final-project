// /make: the effect-stack editor. Builds the same bundle JSON as filters/submit.py; the server
// validates it and renders the official previews with Python. This page only previews.
import {StackRenderer, MODES, DEFAULTS} from './render.js';
import {loadRegions} from './facemask.js';
import {Camera} from './camera.js';
import {loadMesh, mesh, newLens, drag as lensDrag, faceScale, lensJSON, lensFrom, isIdentity} from './lens.js';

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
let photo = null, before = false, queued = false;
let face = null;                 // landmarks of what's shown (webcam or test portrait), or null
let shown = null;                // the same after the lens (what's on screen)
const faces = {};                // test photo -> landmarks (precomputed on the server side)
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
  if (!frozen) { renderer.setPhoto(camera.video); face = camera.face(); frame++; }
  frameOnce();
  $('#facestatus').textContent = face ? '' : 'No face found';
  requestAnimationFrame(live);
}
function changed() { saveDraft(); draw(); }
// Read-only hook for the browser tests (tests/e2e_editor.py): where the face mesh is on screen.
window.__editor = {shown: () => shown, lens: () => state.lens && lensJSON(state.lens)};

function newLayer(type) {
  const t = TYPES[type];
  const L = {type, blend: t.blend, opacity: t.opacity ?? 1, visible: true};
  for (const [k, v] of Object.entries(DEFAULTS[type])) L[k] = Array.isArray(v) ? [...v] : v;
  return L;
}

// ---- sources: webcam (default) or the site's test photos ----------------------------------
async function loadPhoto(name) {
  stopCamera();
  photo = name;
  if (!(name in faces)) {
    const hasFace = document.querySelector(`[data-photo="${name}"]`)?.dataset.face === '1';
    faces[name] = hasFace ? await (await fetch(`/photos/${name}_face.json`)).json() : null;
  }
  const img = new Image();
  img.onload = () => { face = faces[name]; renderer.setPhoto(img); draw(); };
  img.src = `/photos/${name}.jpg`;
  document.querySelectorAll('.photo-pick button[data-photo]').forEach(b => b.classList.toggle('on', b.dataset.photo === name));
}

const camBtn = $('#webcam');
async function startCamera() {
  camBtn.disabled = true;
  status.textContent = 'Starting the camera and face tracking… (it stays on your device)';
  try {
    const c = new Camera();
    await c.start();
    camera = c; frozen = false; photo = null;
    document.querySelectorAll('.photo-pick button[data-photo]').forEach(b => b.classList.remove('on'));
    camBtn.classList.add('on');
    canvas.classList.add('mirror'); overlay.classList.add('mirror');
    status.textContent = '';
    updateLensUI();
    live();
    return true;
  } catch (e) {
    status.textContent = e.name === 'NotAllowedError'
      ? 'Camera access is blocked, so here are the test photos. Allow the camera in your browser to use it.'
      : `No camera (${e.message}), so here are the test photos.`;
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
document.querySelectorAll('.photo-pick button[data-photo]').forEach(b => b.onclick = () => loadPhoto(b.dataset.photo));
const hold = $('#hold');
hold.addEventListener('pointerdown', () => { before = true; draw(); });
['pointerup', 'pointerleave', 'pointercancel'].forEach(e => hold.addEventListener(e, () => { before = false; draw(); }));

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
$('#edit-mesh').onclick = () => { editing = !editing; hover = null; updateLensUI(); draw(); };
$('#freeze').onclick = () => { frozen = !frozen; updateLensUI(); };
$('#lens-undo').onclick = () => {
  const u = lensUndo.pop();
  if (u) { Object.assign(state.lens, u); changed(); }
  updateLensUI();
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
canvas.addEventListener('pointerdown', e => {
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
  if (!editing) return;
  const p = toImage(e);
  mouse = p;
  if (dragging && face) {
    lensDrag(state.lens, face, dragging.i, [p.x - dragging.last.x, p.y - dragging.last.y], brush);
    dragging.last = p;
    draw();
  } else { hover = nearest(p); if (!camera) drawOverlay(); }
});
const endDrag = () => { if (dragging) { dragging = null; saveDraft(); } };
canvas.addEventListener('pointerup', endDrag);
canvas.addEventListener('pointercancel', endDrag);
canvas.addEventListener('pointerleave', () => { hover = null; if (!camera) drawOverlay(); });

function drawOverlay() {
  const w = canvas.width, h = canvas.height;
  if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  if (!editing || !shown || before) return;
  const s = Math.max(w, h) / 900;                   // line widths that read at any size
  const at = i => [shown[i][0] + .5, shown[i][1] + .5];
  ctx.lineWidth = s;
  ctx.strokeStyle = 'rgba(255,255,255,.28)';
  ctx.beginPath();
  for (const [a, b] of mesh().tesselation) { ctx.moveTo(...at(a)); ctx.lineTo(...at(b)); }
  ctx.stroke();
  ctx.strokeStyle = 'rgba(255,170,90,.8)';
  ctx.beginPath();
  for (const [a, b] of mesh().contours) { ctx.moveTo(...at(a)); ctx.lineTo(...at(b)); }
  ctx.stroke();
  ctx.fillStyle = 'rgba(255,255,255,.75)';
  for (let i = 0; i < shown.length; i++) { const [x, y] = at(i); ctx.fillRect(x - s, y - s, 2 * s, 2 * s); }
  const i = dragging ? dragging.i : hover;
  if (i !== null && i !== undefined) {
    const [x, y] = at(i);
    ctx.strokeStyle = ctx.fillStyle = '#ff8a3d';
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
  body.append(maskControls(L));
  if (L.type === 'image')
    body.append(el('label', {className: 'ctl'}, el('span', {}, L._b64 ? 'Replace' : 'Image'),
      el('input', {type: 'file', accept: 'image/*', onchange: e => loadTexture(L, e.target.files[0])})));
  return el('li', {className: 'layer'}, head, body);
}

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
    if (out._b64) { out._img = new Image(); out._img.onload = draw; out._img.src = 'data:image/png;base64,' + out._b64; }
    return out;
  });
  rebuild();
}
function saveDraft() {
  try {
    localStorage.setItem(DRAFT, JSON.stringify({title: state.title, layers: state.layers.map(clean(true)),
                                                lens: state.lens ? lensJSON(state.lens) : null}));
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
Promise.all([loadRegions(), loadMesh()]).then(() => fetch('/api/starters')).then(r => r.json()).then(async starters => {
  presetSel.replaceChildren(...Object.entries(PRESET_LABELS).map(([k, v]) => el('option', {value: k}, v)));
  const sel = $('#starter');
  for (const s of starters) sel.append(el('option', {value: s.name}, s.name));
  sel.onchange = () => {
    const s = starters.find(x => x.name === sel.value);
    if (s && (!state.layers.length || confirm('Replace your layers with this starter?'))) load(s);
    sel.value = '';
  };
  const draft = JSON.parse(localStorage.getItem(DRAFT) || 'null');
  state.lens = draft?.lens ? lensFrom(draft.lens) : newLens('none');
  if (draft && draft.layers) { state.title = draft.title || ''; $('#title').value = state.title; load(draft); }
  else load(starters.find(s => s.name === 'film') || {layers: []});
  updateLensUI();
  // The webcam is the default view; the test photos are the fallback (and what the site renders on).
  if (!(await startCamera())) loadPhoto(document.querySelector('[data-photo]').dataset.photo);
});
$('#title').oninput = e => { state.title = e.target.value; saveDraft(); };
$('#clear').onclick = () => { if (confirm('Remove all layers?')) { state.layers = []; rebuild(); } };

// ---- submit -------------------------------------------------------------------------------
function bundle() {
  const assets = {};
  const layers = [];
  state.layers.forEach((L, i) => {
    if (L.type === 'image' && !L._b64) return;            // no image chosen yet: leave it out
    const o = clean(false)(L);
    if (L.type === 'image') { const name = `texture_${i}.png`; assets[name] = L._b64; o.path = `asset:${name}`; }
    layers.push(o);
  });
  const title = state.title.trim();
  return {format: 'filter-bundle-1', title, look: null,
          lens: isIdentity(state.lens) ? null : lensJSON(state.lens),
          stack: layers.length ? {format: 'layerstack-1', name: title.slice(0, 60) || 'stack', layers} : null, assets};
}

const submit = $('#submit');
if (submit) submit.onclick = async () => {
  const b = bundle();
  if (!b.title) { status.textContent = 'Give your filter a title.'; $('#title').focus(); return; }
  if (!b.stack && !b.lens) { status.textContent = 'Add a layer or a face lens first.'; return; }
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

