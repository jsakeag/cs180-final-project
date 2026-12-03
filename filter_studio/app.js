/* Filter Studio — the web app (user interface). The math lives in the website editor's look.js. */
(function () {
  'use strict';

  const E = window.FilterEngine;
  const LOOKS = window.BUILTIN_LOOKS || {};   // name -> { stats, extras? }
  const RECIPE_FORMAT = 'filter-studio-2';     // -2: sliders are photofilter's controls; -1 used older maths
  const $ = id => document.getElementById(id);

  const MATCH_KEYS = E.MATCH_SLIDERS.map(s => s[0]);
  const ALL_SLIDERS = E.MATCH_SLIDERS.concat(...E.SLIDERS.map(s => s[1]));
  const RANGES = Object.fromEntries(ALL_SLIDERS.map(([k, , lo, hi]) => [k, [lo, hi]]));
  const PERCENT = new Set(['strength', ...MATCH_KEYS]);
  const THUMB_PX = 168;                 // thumbnails are drawn at 2x for sharp screens
  const PREVIEW_PIXELS = 1.2e6;         // live preview resolution budget
  const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform);
  const DEFAULT_HINT = 'Tip: hold Space (or Compare) to see the original  ·  double-click a slider name to reset it  ·  drop a photo anywhere';

  const state = {
    params: Object.assign({}, E.DEFAULTS),
    source: null,          // { canvas, w, h, name }  full-size photo
    fitData: null,         // RGBA bytes of a <= 1280 px copy, for matching
    preview: null,         // { data, w, h }
    previewOut: null,
    thumbData: null,       // square THUMB_PX crop
    match: null,           // { stats, extras, name, kind: 'photo' | 'look', thumbURL }
    model: null,           // match fitted to the current photo, with .extras (a look's zones / HSL)
    lookModels: {},        // built-in looks fitted to the current photo
    activePreset: 'Original',
    comparing: false,
    history: [], histI: -1, restoring: false,
  };

  const ui = { sliders: {}, presetTiles: {}, lookTiles: {} };
  const view = $('view'), viewCtx = view.getContext('2d');

  // ------------------------------------------------------------- helpers
  function debounce(fn, ms) {
    let t = null;
    const d = (...a) => { clearTimeout(t); t = setTimeout(() => { t = null; fn(...a); }, ms); };
    d.flush = () => { if (t) { clearTimeout(t); t = null; fn(); } };
    return d;
  }

  function canvasOf(w, h) {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    return c;
  }

  function scaledData(src, sw, sh, w, h, sx = 0, sy = 0) {
    const c = canvasOf(w, h), ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(src, sx, sy, sw, sh, 0, 0, w, h);
    return ctx.getImageData(0, 0, w, h);
  }

  function fitInside(w, h, maxEdge) {
    const s = Math.min(1, maxEdge / Math.max(w, h));
    return [Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s))];
  }

  function loadImageFile(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error(`Couldn't open “${file.name}”. Try a JPG or PNG (HEIC photos only open in Safari).`));
      };
      img.src = url;
    });
  }

  function download(blob, name) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }

  function baseName(name) { return name.replace(/\.[^.]+$/, ''); }
  function safeName(name) { return name.replace(/&/g, 'and').replace(/[^\w.-]+/g, '_'); }

  // ---------------------------------------------------------- status bar
  const status = $('status');
  let flashTimer = null, flashing = false;
  status.textContent = DEFAULT_HINT;

  function flash(text, ms = 4000) {
    flashing = true;
    status.textContent = text;
    status.classList.add('flash');
    clearTimeout(flashTimer);
    flashTimer = setTimeout(() => {
      flashing = false;
      status.classList.remove('flash');
      status.textContent = DEFAULT_HINT;
    }, ms);
  }

  document.addEventListener('pointerover', e => {
    if (flashing) return;
    const el = e.target.closest && e.target.closest('[data-hint]');
    status.textContent = el ? el.dataset.hint : DEFAULT_HINT;
  });

  function busy(on, text) {
    const b = $('busy');
    b.textContent = text || 'Working…';
    b.classList.toggle('show', on);
  }

  // ------------------------------------------------------------- sliders
  function buildSliders() {
    MATCH_KEYS.forEach((k, i) => $('matchSliders').appendChild(sliderEl(...E.MATCH_SLIDERS[i])));
    const host = $('sliderSections');
    for (const [section, items] of E.SLIDERS) {
      const head = document.createElement('div');
      head.className = 'section-head';
      head.innerHTML = `<span>${section}</span>`;
      const reset = document.createElement('button');
      reset.className = 'link';
      reset.textContent = 'Reset';
      reset.dataset.hint = `Reset the ${section.toLowerCase()} sliders`;
      reset.addEventListener('click', () => resetKeys(items.map(i => i[0])));
      head.appendChild(reset);
      const card = document.createElement('div');
      card.className = 'card';
      items.forEach(item => card.appendChild(sliderEl(...item)));
      host.append(head, card);
    }
    document.querySelector('[data-reset="match"]').addEventListener('click', () => resetKeys(MATCH_KEYS));
  }

  function sliderEl(key, label, lo, hi, hint) {
    const row = document.createElement('div');
    row.className = 'slider';
    row.dataset.hint = `${label}: ${hint}`;
    const top = document.createElement('div');
    top.className = 'slider-top';
    const lab = document.createElement('label');
    lab.htmlFor = `s_${key}`;
    lab.textContent = label;
    const val = document.createElement('span');
    val.className = 'slider-value';
    top.append(lab, val);
    const input = document.createElement('input');
    input.type = 'range';
    input.id = `s_${key}`;
    input.min = lo; input.max = hi; input.step = 1;
    input.value = state.params[key];
    if (E.HUE_KEYS.includes(key)) input.classList.add('hue');
    else if (lo < 0) input.classList.add('centered');
    input.addEventListener('input', () => setParams({ [key]: Number(input.value) }));
    for (const el of [lab, val]) el.addEventListener('dblclick', () => resetKeys([key]));
    row.append(top, input);
    ui.sliders[key] = { input, val };
    updateSliderUI(key);
    return row;
  }

  function updateSliderUI(key) {
    const s = ui.sliders[key];
    if (!s) return;
    const v = state.params[key], [lo, hi] = RANGES[key];
    if (Number(s.input.value) !== v) s.input.value = v;
    if (E.HUE_KEYS.includes(key)) {
      s.val.innerHTML = `<i class="dot" style="background:${E.rgbToHex(E.hueToRgb(v))}"></i>`;
      return;
    }
    s.val.textContent = PERCENT.has(key) ? `${v}%` : lo < 0 && v > 0 ? `+${v}` : `${v}`;
    s.val.classList.toggle('changed', v !== E.DEFAULTS[key]);
    const pct = x => `${((x - lo) / (hi - lo)) * 100}%`;
    if (lo < 0) {
      s.input.style.setProperty('--from', pct(Math.min(0, v)));
      s.input.style.setProperty('--to', pct(Math.max(0, v)));
    } else {
      s.input.style.setProperty('--fill', pct(v));
    }
  }

  function setParams(changes) {
    let changed = false;
    for (const [k, v] of Object.entries(changes)) {
      if (!(k in E.DEFAULTS)) continue;
      const n = Math.round(Number(v));
      if (!Number.isFinite(n) || state.params[k] === n) continue;
      state.params[k] = n;
      updateSliderUI(k);
      changed = true;
    }
    if (changed) {
      scheduleRender();
      scheduleThumbs();
      scheduleHistory();
    }
  }

  function resetKeys(keys) {
    setParams(Object.fromEntries(keys.map(k => [k, E.DEFAULTS[k]])));
  }

  function resetAll() {
    const keep = state.match ? Object.fromEntries(MATCH_KEYS.map(k => [k, state.params[k]])) : {};
    setParams(Object.assign({}, E.DEFAULTS, keep));
    selectPreset('Original');
    flash('Sliders reset.');
  }

  // ------------------------------------------------------- preset strip
  function buildTiles() {
    for (const name of Object.keys(E.PRESETS)) {
      ui.presetTiles[name] = tileEl(name, `Start from the “${name}” preset`, () => applyPreset(name));
      $('presetTiles').appendChild(ui.presetTiles[name].el);
    }
    for (const name of Object.keys(LOOKS)) {
      ui.lookTiles[name] = tileEl(name, `Your CS180 “${name}” look. Click to match it, click again to remove`,
                                  () => toggleLook(name));
      $('lookTiles').appendChild(ui.lookTiles[name].el);
    }
    if (!Object.keys(LOOKS).length) $('lookTiles').closest('.strip-group').hidden = true;
    selectPreset('Original');
  }

  function tileEl(name, hint, onClick) {
    const el = document.createElement('button');
    el.className = 'tile';
    el.dataset.hint = hint;
    const c = canvasOf(THUMB_PX, THUMB_PX);
    const label = document.createElement('span');
    label.textContent = name;
    el.append(c, label);
    el.addEventListener('click', onClick);
    return { el, canvas: c, ctx: c.getContext('2d') };
  }

  function selectPreset(name) {
    state.activePreset = name;
    for (const [n, t] of Object.entries(ui.presetTiles)) t.el.classList.toggle('active', n === name);
  }

  function markActiveLook() {
    const active = state.match && state.match.kind === 'look' ? state.match.name : null;
    for (const [n, t] of Object.entries(ui.lookTiles)) t.el.classList.toggle('active', n === active);
  }

  function applyPreset(name) {
    const keep = Object.fromEntries(MATCH_KEYS.map(k => [k, state.params[k]]));
    setParams(Object.assign({}, E.PRESETS[name], keep));
    selectPreset(name);
    flash(`Preset: ${name}. Fine-tune it with the sliders on the right.`);
  }

  function refreshThumbs() {
    if (!state.thumbData) return;
    const src = state.thumbData.data;
    const draw = (tile, p, model) => {
      const out = E.render(src, THUMB_PX, THUMB_PX, p, model);
      tile.ctx.putImageData(new ImageData(out, THUMB_PX, THUMB_PX), 0, 0);
    };
    const keep = Object.fromEntries(MATCH_KEYS.map(k => [k, state.params[k]]));
    for (const [name, tile] of Object.entries(ui.presetTiles)) {
      draw(tile, Object.assign({}, E.PRESETS[name], keep), state.model);
    }
    for (const [name, tile] of Object.entries(ui.lookTiles)) {
      draw(tile, state.params, withExtras(state.lookModels[name], LOOKS[name].extras));
    }
  }
  const scheduleThumbs = debounce(refreshThumbs, 250);

  // ---------------------------------------------------------- matched look
  function toggleLook(name) {
    if (state.match && state.match.kind === 'look' && state.match.name === name) {
      setMatch(null);
      flash(`Removed the “${name}” look.`);
      return;
    }
    setMatch(builtinMatch(name));
    flash(`Matching your CS180 “${name}” look. Adjust Look amount, Copy light and Copy colors to taste.`);
  }

  function builtinMatch(name) {
    return { stats: LOOKS[name].stats, extras: LOOKS[name].extras || null, name, kind: 'look', thumbURL: null };
  }

  /** A fitted model plus a look's extras, as look.js takes them (extras work even before a fit). */
  function withExtras(model, extras) {
    if (!extras) return model || null;
    return Object.assign({}, model || {}, { extras });
  }

  function fitMatch() {
    const m = state.match;
    if (!m) { state.model = null; return; }
    let fitted = null;
    if (state.fitData) {
      fitted = m.kind === 'look' && state.lookModels[m.name] && LOOKS[m.name] && m.stats === LOOKS[m.name].stats
        ? state.lookModels[m.name]
        : E.fitModel(state.fitData.data, m.stats);
    }
    state.model = withExtras(fitted, m.extras);
  }

  function setMatch(match) {
    state.match = match;
    fitMatch();
    // card
    $('matchEmpty').hidden = !!match;
    $('matchFull').hidden = !match;
    const prev = $('refPreview');
    prev.innerHTML = '';
    if (match) {
      if (match.thumbURL) {
        const img = document.createElement('img');
        img.src = match.thumbURL;
        img.alt = `Reference photo ${match.name}`;
        prev.appendChild(img);
      } else {
        // No picture (a saved look): show its colors, from darkest to brightest zone.
        const pal = document.createElement('div');
        pal.className = 'palette';
        pal.title = 'The look’s colors, from shadows to highlights';
        match.stats.zone_mean.forEach((c, k) => {
          if ((match.stats.zone_weight || [])[k] < 1) return;     // tonal zone not in the photo
          const i = document.createElement('i');
          i.style.background = E.rgbToHex(c);
          pal.appendChild(i);
        });
        prev.appendChild(pal);
      }
      $('refName').textContent = match.kind === 'look' ? `CS180 look: ${match.name}` : match.name;
    }
    markActiveLook();
    scheduleRender();
    scheduleThumbs();
    scheduleHistory();
  }

  async function chooseReference(file) {
    busy(true, 'Reading look…');
    try {
      const img = await loadImageFile(file);
      const [w, h] = fitInside(img.naturalWidth, img.naturalHeight, E.FIT_EDGE);
      const data = scaledData(img, img.naturalWidth, img.naturalHeight, w, h);
      const stats = E.referenceStats(data.data);
      const [tw, th] = fitInside(img.naturalWidth, img.naturalHeight, 640);
      const tc = canvasOf(tw, th);
      tc.getContext('2d').drawImage(img, 0, 0, tw, th);
      setMatch({ stats, name: baseName(file.name), kind: 'photo', thumbURL: tc.toDataURL('image/jpeg', 0.85) });
      flash(`Copying the look of “${baseName(file.name)}”. Adjust Look amount, Copy light and Copy colors to taste.`);
    } catch (err) {
      flash(err.message, 7000);
    } finally {
      busy(false);
    }
  }

  // --------------------------------------------------------------- photo
  function setSource(canvas, name) {
    const w = canvas.width, h = canvas.height;
    state.source = { canvas, w, h, name };
    const [fw, fh] = fitInside(w, h, E.FIT_EDGE);
    state.fitData = scaledData(canvas, w, h, fw, fh);
    const s = Math.min(w, h);
    state.thumbData = scaledData(canvas, s, s, THUMB_PX, THUMB_PX, (w - s) / 2, (h - s) / 2);
    state.lookModels = {};
    for (const [n, look] of Object.entries(LOOKS)) state.lookModels[n] = E.fitModel(state.fitData.data, look.stats);
    fitMatch();
    $('photoName').textContent = `${name}  ·  ${w}×${h}`;
    state.preview = null;
    layoutPreview();
    refreshThumbs();
  }

  async function openPhoto(file) {
    busy(true, 'Opening…');
    try {
      const img = await loadImageFile(file);
      const c = canvasOf(img.naturalWidth, img.naturalHeight);
      c.getContext('2d').drawImage(img, 0, 0);
      setSource(c, baseName(file.name));
      flash(`Opened ${file.name}`);
    } catch (err) {
      flash(err.message, 7000);
    } finally {
      busy(false);
    }
  }

  function loadSample() {
    const w = 900, h = 600, c = canvasOf(w, h);
    c.getContext('2d').putImageData(new ImageData(E.sampleImage(w, h), w, h), 0, 0);
    setSource(c, 'Sample image');
  }

  // ------------------------------------------------------------- preview
  function layoutPreview() {
    if (!state.source) return;
    const { canvas, w, h } = state.source;
    const stage = $('stage');
    const availW = Math.max(100, stage.clientWidth - 40), availH = Math.max(100, stage.clientHeight - 40);
    const dpr = window.devicePixelRatio || 1;
    const cssScale = Math.min(availW / w, availH / h);
    const pxScale = Math.min(cssScale * dpr, Math.sqrt(PREVIEW_PIXELS / (w * h)), 1);
    const pw = Math.max(1, Math.round(w * pxScale)), ph = Math.max(1, Math.round(h * pxScale));
    view.style.width = `${Math.round(w * cssScale)}px`;
    view.style.height = `${Math.round(h * cssScale)}px`;
    if (state.preview && state.preview.w === pw && state.preview.h === ph) return;
    view.width = pw; view.height = ph;
    const d = scaledData(canvas, w, h, pw, ph);
    state.preview = { data: d.data, w: pw, h: ph, original: d };
    state.previewOut = new ImageData(pw, ph);
    renderNow();
  }

  let frame = 0;
  function scheduleRender() {
    if (!frame) frame = requestAnimationFrame(() => { frame = 0; renderNow(); });
  }

  function renderNow() {
    const pv = state.preview;
    if (!pv) return;
    E.render(pv.data, pv.w, pv.h, state.params, state.model, state.previewOut.data, { fast: true });
    show();
  }

  function show() {
    const pv = state.preview;
    if (!pv) return;
    viewCtx.putImageData(state.comparing ? pv.original : state.previewOut, 0, 0);
    $('badge').classList.toggle('show', state.comparing);
  }

  function setCompare(on) {
    if (state.comparing === on) return;
    state.comparing = on;
    $('compareBtn').classList.toggle('held', on);
    show();
  }

  // ------------------------------------------------------------- history
  function snapshot() { return { params: Object.assign({}, state.params), match: state.match }; }

  function sameSnap(a, b) {
    return a.match === b.match && Object.keys(a.params).every(k => a.params[k] === b.params[k]);
  }

  function commitHistory() {
    const snap = snapshot();
    if (state.histI >= 0 && sameSnap(state.history[state.histI], snap)) return;
    state.history.splice(state.histI + 1);
    state.history.push(snap);
    if (state.history.length > 100) state.history.shift();
    state.histI = state.history.length - 1;
    updateUndoButtons();
  }
  const scheduleHistory = debounce(() => { if (!state.restoring) commitHistory(); }, 350);

  function updateUndoButtons() {
    $('undoBtn').disabled = state.histI <= 0;
    $('redoBtn').disabled = state.histI >= state.history.length - 1;
  }

  function restore(snap) {
    state.restoring = true;
    setParams(snap.params);
    if (snap.match !== state.match) setMatch(snap.match);
    // let the debounced history call see restoring=true, then clear it
    setTimeout(() => { state.restoring = false; }, 400);
    updateUndoButtons();
  }

  function undo() {
    scheduleHistory.flush();
    if (state.histI > 0) { state.histI -= 1; restore(state.history[state.histI]); flash('Undo'); }
  }

  function redo() {
    if (state.histI < state.history.length - 1) { state.histI += 1; restore(state.history[state.histI]); flash('Redo'); }
  }

  // ------------------------------------------------------------ exporting
  function savePhoto() {
    if (!state.source) return;
    busy(true, 'Saving full size…');
    setTimeout(() => {
      try {
        const { canvas, w, h, name } = state.source;
        const ctx = canvas.getContext('2d');
        const src = ctx.getImageData(0, 0, w, h);
        const out = new ImageData(w, h);
        E.render(src.data, w, h, state.params, state.model, out.data);
        const oc = canvasOf(w, h);
        oc.getContext('2d').putImageData(out, 0, 0);
        oc.toBlob(blob => {
          busy(false);
          if (!blob) { flash('Sorry, the browser could not save that photo.', 6000); return; }
          const file = `${safeName(name)}_filtered.jpg`;
          download(blob, file);
          flash(`Saved ${file} to your downloads.`);
        }, 'image/jpeg', 0.95);
      } catch (err) {
        busy(false);
        flash(`Couldn't save: ${err.message}`, 7000);
      }
    }, 30);
  }

  function exportLut() {
    const base = state.match ? state.match.name : state.activePreset;
    const file = `My_${safeName(base)}_filter.cube`;
    const text = E.cubeText(baseName(file), state.params, state.model);
    download(new Blob([text], { type: 'text/plain' }), file);
    const notes = [];
    const p = state.params;
    if (p.grain || p.vignette || p.clarity || p.texture) {
      notes.push('clarity, fine detail, grain and vignette aren’t in LUTs, so add those in your editing app');
    }
    if (state.model && state.model.light) notes.push('the matched look is fitted to this photo, so it suits photos with similar lighting best');
    flash(`Exported ${file}. Load it in Lightroom, Premiere, CapCut, Resolve…` +
          (notes.length ? ` Note: ${notes.join('; ')}.` : ''), notes.length ? 9000 : 5000);
  }

  function saveRecipe() {
    const recipe = { format: RECIPE_FORMAT, settings: Object.assign({}, state.params) };
    if (state.match) {
      recipe.match = { name: state.match.name, stats: state.match.stats };
      if (state.match.extras) recipe.match.extras = state.match.extras;
    }
    download(new Blob([JSON.stringify(recipe, null, 2)], { type: 'application/json' }), 'my_filter_recipe.json');
    flash('Saved my_filter_recipe.json to your downloads.');
  }

  async function loadRecipe(file) {
    try {
      const data = JSON.parse(await file.text());
      if (data.format === 'photofilter-1') {               // a CS180 looks/*.json file
        const look = E.fromProjectLook(data);
        setParams(look.settings);
        const builtin = LOOKS[look.name];      // the same look as a tile: mark that tile
        const same = builtin && JSON.stringify(builtin.extras || null) === JSON.stringify(look.extras);
        setMatch(same ? builtinMatch(look.name)
                      : { stats: look.stats, extras: look.extras, name: look.name, kind: 'photo', thumbURL: null });
        selectPreset('Original');
        flash(`Loaded CS180 look “${look.name}”.`);
        return;
      }
      const settings = data.settings || data;
      setParams(Object.assign({}, E.DEFAULTS, settings));
      if (data.match && data.match.stats) {
        const builtin = LOOKS[data.match.name];
        const extras = data.match.extras || null;
        const isLook = builtin && JSON.stringify(builtin.stats.light_q) === JSON.stringify(data.match.stats.light_q) &&
                       JSON.stringify(builtin.extras || null) === JSON.stringify(extras);
        setMatch(isLook ? builtinMatch(data.match.name)
                        : { stats: data.match.stats, extras, name: data.match.name || baseName(file.name),
                            kind: 'photo', thumbURL: null });
      } else if (state.match) {
        setMatch(null);
      }
      const old = data.format === 'filter-studio-1';
      flash(`Loaded recipe ${file.name}` +
            (old ? ' (made with an older Filter Studio: brightness, contrast, warmth and tint work a little differently now)' : ''),
            old ? 8000 : 4000);
    } catch (err) {
      flash(`Couldn't load “${file.name}”: it isn't a Filter Studio recipe or CS180 look.`, 7000);
    }
  }

  // ---------------------------------------------------------------- wiring
  function onFile(input, handler) {
    input.addEventListener('change', () => {
      const f = input.files && input.files[0];
      input.value = '';
      if (f) handler(f);
    });
  }

  function wire() {
    onFile($('photoInput'), openPhoto);
    onFile($('refInput'), chooseReference);
    onFile($('recipeInput'), loadRecipe);
    const openP = () => $('photoInput').click();
    const openRef = () => $('refInput').click();
    $('openBtn').addEventListener('click', openP);
    for (const id of ['matchBtn', 'chooseRefBtn', 'changeRefBtn']) $(id).addEventListener('click', openRef);
    $('removeRefBtn').addEventListener('click', () => { setMatch(null); flash('Matched look removed.'); });
    $('undoBtn').addEventListener('click', undo);
    $('redoBtn').addEventListener('click', redo);
    $('saveBtn').addEventListener('click', savePhoto);
    $('lutBtn').addEventListener('click', exportLut);
    $('resetAllBtn').addEventListener('click', resetAll);

    // Recipes menu
    const menu = $('recipesMenu'), menuBtn = $('recipesBtn');
    const closeMenu = () => { menu.classList.remove('open'); menuBtn.setAttribute('aria-expanded', 'false'); };
    menuBtn.addEventListener('click', e => {
      e.stopPropagation();
      const open = !menu.classList.contains('open');
      menu.classList.toggle('open', open);
      menuBtn.setAttribute('aria-expanded', String(open));
    });
    document.addEventListener('click', e => { if (!menu.contains(e.target)) closeMenu(); });
    $('saveRecipeBtn').addEventListener('click', () => { closeMenu(); saveRecipe(); });
    $('loadRecipeBtn').addEventListener('click', () => { closeMenu(); $('recipeInput').click(); });

    // Compare: hold the button or Space
    const cmp = $('compareBtn');
    cmp.addEventListener('pointerdown', e => { e.preventDefault(); setCompare(true); });
    for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) cmp.addEventListener(ev, () => setCompare(false));

    document.addEventListener('keydown', e => {
      const mod = IS_MAC ? e.metaKey : e.ctrlKey;
      if (e.key === 'Escape') closeMenu();
      if (e.code === 'Space' && !mod) {
        e.preventDefault();                 // never "click" a focused button with Space
        if (!e.repeat) setCompare(true);
        return;
      }
      if (!mod) return;
      const k = e.key.toLowerCase();
      if (k === 'o') { e.preventDefault(); openP(); }
      else if (k === 's') { e.preventDefault(); savePhoto(); }
      else if (k === 'e') { e.preventDefault(); exportLut(); }
      else if (k === 'z' && e.shiftKey) { e.preventDefault(); redo(); }
      else if (k === 'z') { e.preventDefault(); undo(); }
      else if (k === 'y' && !IS_MAC) { e.preventDefault(); redo(); }
    });
    document.addEventListener('keyup', e => {
      if (e.code === 'Space') { e.preventDefault(); setCompare(false); }
    });
    window.addEventListener('blur', () => setCompare(false));

    // Drag & drop: left half opens the photo, right half copies its look; .json loads a recipe
    const drop = $('drop');
    const hasFiles = e => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
    window.addEventListener('dragover', e => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      drop.hidden = false;
      const zone = e.target.closest && e.target.closest('.drop-zone');
      drop.querySelectorAll('.drop-zone').forEach(z => z.classList.toggle('over', z === zone));
    });
    window.addEventListener('dragleave', e => { if (!e.relatedTarget) drop.hidden = true; });
    window.addEventListener('drop', e => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      drop.hidden = true;
      const file = e.dataTransfer.files[0];
      if (!file) return;
      if (/\.json$/i.test(file.name)) { loadRecipe(file); return; }
      const zone = e.target.closest && e.target.closest('.drop-zone');
      if (zone && zone.dataset.target === 'ref') chooseReference(file);
      else openPhoto(file);
    });

    // Keep the preview sized to the window
    new ResizeObserver(debounce(layoutPreview, 100)).observe($('stage'));

    // Shortcut labels for this platform
    const modLabel = IS_MAC ? '⌘' : 'Ctrl+';
    document.querySelectorAll('[data-hint]').forEach(el => {
      el.dataset.hint = el.dataset.hint.replace(/⇧⌘\/Ctrl /g, IS_MAC ? '⇧⌘' : 'Ctrl+Shift+')
                                       .replace(/⌘\/Ctrl /g, modLabel);
    });
  }

  // ----------------------------------------------------------------- start
  buildSliders();
  buildTiles();
  wire();
  loadSample();
  commitHistory();

  // for testing from the console
  window.FilterStudio = { state, setParams, setMatch, applyPreset, toggleLook, undo, redo, exportLut,
                          savePhoto, saveRecipe, loadRecipe, openPhoto, chooseReference };
})();
