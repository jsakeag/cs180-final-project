/* Filter Studio engine: the filter math, the "match a photo" engine and LUT export.
 *
 * A JavaScript port of filter_studio.py and filters/photofilter.py (the CS180 project's
 * reference matching, from the "Reference Lab RAW Style Matching" notebook).
 * Colors are display sRGB values from 0 to 1.
 */
(function (global) {
  'use strict';

  const LUMA_R = 0.2126, LUMA_G = 0.7152, LUMA_B = 0.0722;

  // ------------------------------------------------------------------ settings
  const DEFAULTS = {
    match_amt: 85, match_light: 85, match_color: 80,
    exposure: 0, contrast: 0, fade: 0,
    warmth: 0, tint: 0, saturation: 0, vibrance: 0,
    shadow_hue: 200, shadow_amt: 0,
    highlight_hue: 40, highlight_amt: 0,
    clarity: 0, texture: 0, grain: 0, vignette: 0,
    strength: 100,
  };

  const MATCH_SLIDERS = [
    ['match_amt', 'Look amount', 0, 100, "How much of the reference photo's look to copy."],
    ['match_light', 'Copy light', 0, 100, "Copy the reference's brightness and contrast."],
    ['match_color', 'Copy colors', 0, 100, "Copy the reference's colors and tints."],
  ];

  const SLIDERS = [
    ['Light', [
      ['exposure', 'Brightness', -100, 100, 'Makes the whole photo brighter or darker.'],
      ['contrast', 'Contrast', -100, 100, 'Right = punchier. Left = softer and flatter.'],
      ['fade', 'Fade', 0, 100, 'Lifts the blacks to grey for a matte, film-like look.'],
    ]],
    ['Color', [
      ['warmth', 'Warmth', -100, 100, 'Right = golden/orange. Left = cool/blue.'],
      ['tint', 'Tint', -100, 100, 'Right = pink/magenta. Left = green.'],
      ['saturation', 'Saturation', -100, 100, 'How colorful. All the way left = black & white.'],
      ['vibrance', 'Vibrance', -100, 100, 'Like saturation, but mostly boosts the dull colors.'],
    ]],
    ['Color grading', [
      ['shadow_hue', 'Shadow color', 0, 360, 'Pick a color for the DARK parts of the photo.'],
      ['shadow_amt', 'Shadow amount', 0, 100, 'How strongly to tint the dark parts.'],
      ['highlight_hue', 'Highlight color', 0, 360, 'Pick a color for the BRIGHT parts of the photo.'],
      ['highlight_amt', 'Highlight amount', 0, 100, 'How strongly to tint the bright parts.'],
    ]],
    ['Detail & effects', [
      ['clarity', 'Clarity', -100, 100, 'Right = crisper, punchier detail. Left = soft and dreamy. (Not included in LUT exports.)'],
      ['texture', 'Fine detail', -100, 100, 'Sharpens (right) or smooths (left) small detail like skin. (Not included in LUT exports.)'],
      ['grain', 'Film grain', 0, 100, 'Adds film-like noise. (Not included in LUT exports.)'],
      ['vignette', 'Vignette', 0, 100, 'Darkens the corners. (Not included in LUT exports.)'],
    ]],
    ['Overall', [
      ['strength', 'Filter strength', 0, 100, 'Mixes your whole filter with the original photo.'],
    ]],
  ];

  const HUE_KEYS = ['shadow_hue', 'highlight_hue'];

  function preset(changes) { return Object.assign({}, DEFAULTS, changes || {}); }

  const PRESETS = {
    'Original': preset(),
    'Faded Film': preset({ contrast: 7, fade: 35, warmth: 12, saturation: -14, shadow_hue: 190, shadow_amt: 30,
                           highlight_hue: 35, highlight_amt: 25, grain: 30, vignette: 20 }),
    'Golden Hour': preset({ exposure: 12, contrast: 6, warmth: 55, tint: 23, saturation: 14,
                            highlight_hue: 40, highlight_amt: 40, vignette: 25 }),
    'Moody Teal': preset({ exposure: -21, contrast: 14, fade: 10, warmth: -13, saturation: -26,
                           shadow_hue: 185, shadow_amt: 55, highlight_hue: 30, highlight_amt: 30, vignette: 40 }),
    'Clean & Bright': preset({ exposure: 32, contrast: -11, fade: 8, warmth: 7, saturation: -4,
                               highlight_hue: 50, highlight_amt: 10 }),
    'Vintage 70s': preset({ contrast: 3, fade: 30, warmth: 43, tint: 15, saturation: -18, shadow_hue: 140,
                            shadow_amt: 30, highlight_hue: 45, highlight_amt: 35, grain: 40, vignette: 35 }),
    'Cool Winter': preset({ exposure: 18, contrast: 4, warmth: -45, saturation: -17, fade: 10,
                            shadow_hue: 220, shadow_amt: 25, highlight_hue: 200, highlight_amt: 15 }),
    'Black & White Matte': preset({ saturation: -100, contrast: 11, fade: 20, grain: 35, vignette: 30 }),
  };

  // -------------------------------------------------------------------- helpers
  function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

  function hueToRgb(h) {               // HSV with full saturation and value
    h = (((h % 360) + 360) % 360) / 60;
    const i = Math.floor(h), f = h - i, q = 1 - f;
    switch (i % 6) {
      case 0: return [1, f, 0];
      case 1: return [q, 1, 0];
      case 2: return [0, 1, f];
      case 3: return [0, q, 1];
      case 4: return [f, 0, 1];
      default: return [1, 0, q];
    }
  }

  function rgbToHex(c) {
    return '#' + c.map(v => Math.round(clamp01(v) * 255).toString(16).padStart(2, '0')).join('');
  }

  // Seeded random numbers, so grain and sampling are the same every time.
  function mulberry32(seed) {
    return function () {
      seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // ------------------------------------------------- match engine (filters/photofilter.py)
  const QS = Array.from({ length: 25 }, (_, i) => 0.01 + i * (0.98 / 24));
  const GRID_N = 1024;
  const GRID = new Float64Array(GRID_N);
  for (let i = 0; i < GRID_N; i++) GRID[i] = i / (GRID_N - 1);
  const CENTERS = [0, 0.25, 0.5, 0.75, 1];
  const SAMPLES = 40000;
  const FIT_EDGE = 1280;

  function zoneWeights(y, out) {
    let s = 0;
    for (let k = 0; k < 5; k++) {
      const z = 1 - Math.abs(y - CENTERS[k]) / 0.25;
      out[k] = z > 0 ? z : 0;
      s += out[k];
    }
    s = Math.max(s, 1e-8);
    for (let k = 0; k < 5; k++) out[k] /= s;
    return out;
  }

  // np.quantile with linear interpolation, on an already sorted array
  function quantilesSorted(sorted, qs) {
    const n = sorted.length;
    return qs.map(q => {
      const pos = q * (n - 1), i = Math.floor(pos), f = pos - i;
      return i + 1 < n ? sorted[i] + (sorted[i + 1] - sorted[i]) * f : sorted[n - 1];
    });
  }

  function quantiles(values, qs) {
    const s = Float64Array.from(values).sort();
    return quantilesSorted(s, qs);
  }

  function ptp(values) {
    let lo = Infinity, hi = -Infinity;
    for (const v of values) { if (v < lo) lo = v; if (v > hi) hi = v; }
    return hi - lo;
  }

  // Up to SAMPLES pixels (Float64Array of r,g,b triples) from RGBA bytes.
  function samplePixels(rgba) {
    const n = rgba.length / 4;
    let idx;
    if (n <= SAMPLES) {
      idx = null;
    } else {
      const rand = mulberry32(41);
      const all = new Uint32Array(n);
      for (let i = 0; i < n; i++) all[i] = i;
      for (let i = 0; i < SAMPLES; i++) {           // partial Fisher-Yates
        const j = i + Math.floor(rand() * (n - i));
        const t = all[i]; all[i] = all[j]; all[j] = t;
      }
      idx = all.subarray(0, SAMPLES);
    }
    const m = idx ? idx.length : n;
    const out = new Float64Array(m * 3);
    for (let i = 0; i < m; i++) {
      const p = (idx ? idx[i] : i) * 4;
      out[i * 3] = rgba[p] / 255; out[i * 3 + 1] = rgba[p + 1] / 255; out[i * 3 + 2] = rgba[p + 2] / 255;
    }
    return out;
  }

  function lightOf(s) {
    const n = s.length / 3, y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = s[i * 3] * LUMA_R + s[i * 3 + 1] * LUMA_G + s[i * 3 + 2] * LUMA_B;
    return y;
  }

  function channel(s, c) {
    const n = s.length / 3, v = new Float64Array(n);
    for (let i = 0; i < n; i++) v[i] = s[i * 3 + c];
    return v;
  }

  /** What a saved look stores: statistics of the reference photo's pixels. */
  function referenceStats(rgba) {
    const b = samplePixels(rgba);
    const n = b.length / 3;
    const y = lightOf(b);
    const zw = new Float64Array(5), wsum = [0, 0, 0, 0, 0];
    const means = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < n; i++) {
      zoneWeights(y[i], zw);
      for (let k = 0; k < 5; k++) {
        wsum[k] += zw[k];
        for (let c = 0; c < 3; c++) means[k][c] += zw[k] * b[i * 3 + c];
      }
    }
    for (let k = 0; k < 5; k++) for (let c = 0; c < 3; c++) means[k][c] /= Math.max(wsum[k], 1);
    return {
      light_q: quantiles(y, QS),
      rgb_q: [0, 1, 2].map(c => quantiles(channel(b, c), QS)),
      zone_mean: means,
      zone_weight: wsum,
    };
  }

  // scipy.interpolate.PchipInterpolator, evaluated on GRID
  function pchipOnGrid(x, y) {
    const n = x.length, h = [], m = [];
    for (let i = 0; i < n - 1; i++) { h.push(x[i + 1] - x[i]); m.push((y[i + 1] - y[i]) / h[i]); }
    const d = new Array(n).fill(0);
    if (n === 2) {
      d[0] = d[1] = m[0];
    } else {
      for (let k = 1; k < n - 1; k++) {
        const m0 = m[k - 1], m1 = m[k];
        if (Math.sign(m0) !== Math.sign(m1) || m0 === 0 || m1 === 0) { d[k] = 0; continue; }
        const w1 = 2 * h[k] + h[k - 1], w2 = h[k] + 2 * h[k - 1];
        d[k] = (w1 + w2) / (w1 / m0 + w2 / m1);
      }
      const edge = (h0, h1, m0, m1) => {
        let dd = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
        if (Math.sign(dd) !== Math.sign(m0)) dd = 0;
        else if (Math.sign(m0) !== Math.sign(m1) && Math.abs(dd) > Math.abs(3 * m0)) dd = 3 * m0;
        return dd;
      };
      d[0] = edge(h[0], h[1], m[0], m[1]);
      d[n - 1] = edge(h[n - 2], h[n - 3], m[n - 2], m[n - 3]);
    }
    const out = new Float64Array(GRID_N);
    let seg = 0;
    for (let g = 0; g < GRID_N; g++) {
      const t0 = GRID[g];
      while (seg < n - 2 && t0 > x[seg + 1]) seg++;
      const hh = h[seg], t = (t0 - x[seg]) / hh, t2 = t * t, t3 = t2 * t;
      out[g] = (2 * t3 - 3 * t2 + 1) * y[seg] + (t3 - 2 * t2 + t) * hh * d[seg] +
               (-2 * t3 + 3 * t2) * y[seg + 1] + (t3 - t2) * hh * d[seg + 1];
    }
    return out;
  }

  function fitCurve(xa, yb, maxShift, flat) {
    // Duplicate quantiles happen in flat/clipped areas; average them (np.unique).
    const ux = [], uy = [];
    for (let i = 0; i < xa.length; i++) {
      if (ux.length && xa[i] === ux[ux.length - 1]) {
        const last = uy[uy.length - 1];
        last.sum += yb[i]; last.n += 1;
      } else { ux.push(xa[i]); uy.push({ sum: yb[i], n: 1 }); }
    }
    const lut = new Float64Array(GRID_N);
    if (ux.length < 3 || flat) { lut.set(GRID); return lut; }
    const xx = [0], yy = [0];
    for (let i = 0; i < ux.length; i++) {
      if (ux[i] > 1e-5 && ux[i] < 1 - 1e-5) { xx.push(ux[i]); yy.push(uy[i].sum / uy[i].n); }
    }
    xx.push(1); yy.push(1);
    for (let i = 1; i < yy.length; i++) yy[i] = Math.max(yy[i], yy[i - 1]);   // monotonic
    const raw = pchipOnGrid(xx, yy);
    for (let g = 0; g < GRID_N; g++) {
      const v = Math.min(Math.max(raw[g], GRID[g] - maxShift), GRID[g] + maxShift);
      lut[g] = clamp01(0.15 * GRID[g] + 0.85 * v);
    }
    return lut;
  }

  function interpGrid(v, lut) {          // np.interp(v, GRID, lut)
    if (v <= 0) return lut[0];
    if (v >= 1) return lut[GRID_N - 1];
    const pos = v * (GRID_N - 1), i = pos | 0;
    return lut[i] + (lut[i + 1] - lut[i]) * (pos - i);
  }

  /** Fit a reference's statistics to the photo being edited (RGBA bytes, <= 1280 px). */
  function fitModel(rgba, stats) {
    const a = samplePixels(rgba);
    const n = a.length / 3;
    const ya = lightOf(a);
    const light = fitCurve(quantiles(ya, QS), stats.light_q, 0.30, ptp(ya) < 1e-4);
    const at = new Float64Array(a.length);
    for (let i = 0; i < n; i++) {
      const shift = interpGrid(ya[i], light) - ya[i];
      at[i * 3] = a[i * 3] + shift; at[i * 3 + 1] = a[i * 3 + 1] + shift; at[i * 3 + 2] = a[i * 3 + 2] + shift;
    }
    const rgb = [0, 1, 2].map(c => {
      const ac = channel(at, c).map(clamp01);
      return fitCurve(quantiles(ac, QS), stats.rgb_q[c], 0.18, ptp(ac) < 1e-4);
    });
    const yt = lightOf(at), zw = new Float64Array(5);
    const wa = [0, 0, 0, 0, 0], ma = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < n; i++) {
      zoneWeights(clamp01(yt[i]), zw);
      for (let k = 0; k < 5; k++) {
        wa[k] += zw[k];
        for (let c = 0; c < 3; c++) ma[k][c] += at[i * 3 + c] * zw[k];
      }
    }
    const zones = [];
    for (let k = 0; k < 5; k++) {
      const d = [0, 1, 2].map(c => {
        const diff = stats.zone_mean[k][c] - ma[k][c] / Math.max(wa[k], 1);
        return Math.min(Math.max(diff, -0.15), 0.15);
      });
      const dl = d[0] * LUMA_R + d[1] * LUMA_G + d[2] * LUMA_B;
      const rel = Math.min(1, wa[k] / 200, stats.zone_weight[k] / 200);
      zones.push(d.map(v => (v - dl) * rel));
    }
    return { light, rgb, zones };
  }

  // ------------------------------------------------------------- the grader
  // The sliders are photofilter.py's controls (the ones tune.py and camera.py use), so a CS180 look
  // renders the same here as there. Only grain and vignette are Filter Studio's own.
  // filter_studio/tests/test_parity.py checks this against photofilter.py.

  /** Slider values -> photofilter controls. extras: a look's zones and HSL (no sliders for those). */
  function toControls(p, extras) {
    const zones = (extras && extras.zones) || [0, 0, 0, 0, 0];
    return {
      strength: p.match_amt / 100, tone: p.match_light / 100, color: p.match_color / 100,
      exposure: p.exposure / 50, temperature: p.warmth / 100, tint: -p.tint / 100,
      contrast: p.contrast / 200, saturation: 1 + p.saturation / 100, vibrance: p.vibrance / 200,
      clarity: p.clarity / 200, texture: p.texture / 200, zones: zones.slice(),
      shadow_hue: p.shadow_hue, shadow_amt: p.shadow_amt / 100, highlight_hue: p.highlight_hue,
      highlight_amt: p.highlight_amt / 100, fade: p.fade / 100, mix: p.strength / 100,
    };
  }

  /** photofilter controls -> slider values (the inverse of toControls, rounded to whole steps). */
  function fromControls(c) {
    const r = v => Math.max(-100, Math.min(100, Math.round(v)));
    return {
      match_amt: Math.round(100 * (c.strength ?? 0.85)), match_light: Math.round(100 * (c.tone ?? 0.85)),
      match_color: Math.round(100 * (c.color ?? 0.80)), exposure: r(50 * (c.exposure || 0)),
      warmth: r(100 * (c.temperature || 0)), tint: r(-100 * (c.tint || 0)),
      contrast: r(200 * (c.contrast || 0)), saturation: r(100 * ((c.saturation ?? 1) - 1)),
      vibrance: r(200 * (c.vibrance || 0)), clarity: r(200 * (c.clarity || 0)), texture: r(200 * (c.texture || 0)),
      shadow_hue: Math.round(c.shadow_hue ?? 200) % 360, shadow_amt: Math.round(100 * (c.shadow_amt || 0)),
      highlight_hue: Math.round(c.highlight_hue ?? 40) % 360, highlight_amt: Math.round(100 * (c.highlight_amt || 0)),
      fade: Math.round(100 * (c.fade || 0)), strength: Math.round(100 * (c.mix ?? 1)),
    };
  }

  // photofilter.srgb_decode / srgb_encode (negative values become 0, as there)
  function srgbDecode(v) {
    if (v <= 0) return 0;
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  }
  function srgbEncode(v) {
    if (v <= 0) return 0;
    return v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
  }

  // photofilter.hsl_mixer (matplotlib's rgb_to_hsv / hsv_to_rgb), on one pixel
  const HUE_CENTERS = [0, 30, 60, 120, 180, 240, 280, 320].map(h => h / 360);
  const HSL_BANDS = ['red', 'orange', 'yellow', 'green', 'aqua', 'blue', 'purple', 'magenta'];
  function makeHslMixer(hsl) {
    const bands = HSL_BANDS.map(n => (hsl && hsl[n]) || [0, 0, 0]);
    if (!bands.some(b => b[0] || b[1] || b[2])) return null;
    const sigma = 24 / 360;
    return function (r, g, b, out) {
      r = clamp01(r); g = clamp01(g); b = clamp01(b);
      const v = Math.max(r, g, b), delta = v - Math.min(r, g, b);
      let s = v > 0 ? delta / v : 0, h = 0;
      if (delta > 0) {
        if (r === v) h = (g - b) / delta;
        if (g === v) h = 2 + (b - r) / delta;
        if (b === v) h = 4 + (r - g) / delta;
        h = (((h / 6) % 1) + 1) % 1;
      }
      let dh = 0, ds = 0, dv = 0, total = 0;
      for (let k = 0; k < 8; k++) {
        let d = Math.abs((((h - HUE_CENTERS[k] + 0.5) % 1) + 1) % 1 - 0.5);
        const w = Math.exp(-0.5 * (d / sigma) * (d / sigma));
        dh += w * bands[k][0] / 360; ds += w * bands[k][1]; dv += w * bands[k][2]; total += w;
      }
      total = Math.max(total, 1e-6);
      const neutral = clamp01(s / 0.15);
      h = ((((h + dh / total * neutral) % 1) + 1) % 1);
      s = clamp01(s * (1 + ds / total));
      const vv = clamp01(v + dv / total * neutral);
      // hsv -> rgb
      const h6 = h * 6, i = Math.floor(h6), f = h6 - i;
      const pp = vv * (1 - s), q = vv * (1 - s * f), t = vv * (1 - s * (1 - f));
      switch (((i % 6) + 6) % 6) {
        case 0: out[0] = vv; out[1] = t; out[2] = pp; break;
        case 1: out[0] = q; out[1] = vv; out[2] = pp; break;
        case 2: out[0] = pp; out[1] = vv; out[2] = t; break;
        case 3: out[0] = pp; out[1] = q; out[2] = vv; break;
        case 4: out[0] = t; out[1] = pp; out[2] = vv; break;
        default: out[0] = vv; out[1] = pp; out[2] = q;
      }
      if (s === 0) { out[0] = out[1] = out[2] = vv; }
      return out;
    };
  }

  /**
   * The per-pixel filter in two parts, around photofilter's clarity/texture step:
   *   look(r, g, b, out): photofilter.grade_pixels (matched look, exposure .. HSL)
   *   finish(r0, g0, b0, r, g, b, out): photofilter.finish (split toning, fade, mix; r0.. = original)
   * model = fitted matched look (may be null), optionally with .extras = { zones, hsl } from a CS180 look.
   */
  function makeStages(p, model) {
    const extras = (model && model.extras) || null;
    const c = toControls(p, extras);
    const useModel = !!(model && model.light);
    const L = useModel ? model.light : null, Z = useModel ? model.zones : null;
    const R0 = useModel ? model.rgb[0] : null, R1 = useModel ? model.rgb[1] : null, R2 = useModel ? model.rgb[2] : null;
    const expMul = Math.pow(2, c.exposure);
    const mulR = 1 + c.temperature * 0.15, mulG = 1 + c.tint * 0.10, mulB = 1 - c.temperature * 0.15;
    const lifts = c.zones, useZones = lifts.some(v => v);
    const hsl = makeHslMixer(extras && extras.hsl);
    const zw = new Float64Array(5), tmp = new Float64Array(3);

    function look(r0, g0, b0, out) {
      let r = r0, g = g0, b = b0;
      if (useModel) {
        // photofilter.apply_model: light curve, colour curves, zone offsets; then blend by strength
        const y = r * LUMA_R + g * LUMA_G + b * LUMA_B;
        const s = c.tone * (interpGrid(y, L) - y);
        const br = r + s, bg = g + s, bb = b + s;
        let dr = interpGrid(clamp01(br), R0) - br;
        let dg = interpGrid(clamp01(bg), R1) - bg;
        let db = interpGrid(clamp01(bb), R2) - bb;
        const dl = dr * LUMA_R + dg * LUMA_G + db * LUMA_B;
        dr -= dl; dg -= dl; db -= dl;
        zoneWeights(clamp01(br * LUMA_R + bg * LUMA_G + bb * LUMA_B), zw);
        let or = 0, og = 0, ob = 0;
        for (let z = 0; z < 5; z++) { or += zw[z] * Z[z][0]; og += zw[z] * Z[z][1]; ob += zw[z] * Z[z][2]; }
        // (render's per-region exposure step, an sRGB round trip, turns negatives into 0 before the blend)
        const lr = Math.max(0, br + c.color * (0.65 * dr + 0.35 * or));
        const lg = Math.max(0, bg + c.color * (0.65 * dg + 0.35 * og));
        const lb = Math.max(0, bb + c.color * (0.65 * db + 0.35 * ob));
        r += c.strength * (lr - r); g += c.strength * (lg - g); b += c.strength * (lb - b);
      }
      // Exposure, in linear light
      r = srgbEncode(srgbDecode(r) * expMul); g = srgbEncode(srgbDecode(g) * expMul); b = srgbEncode(srgbDecode(b) * expMul);
      // Temperature and tint
      r *= mulR; g *= mulG; b *= mulB;
      // Tonal zone lifts
      if (useZones) {
        zoneWeights(clamp01(r * LUMA_R + g * LUMA_G + b * LUMA_B), zw);
        let lift = 0;
        for (let z = 0; z < 5; z++) lift += zw[z] * lifts[z];
        r += lift; g += lift; b += lift;
      }
      // Contrast around mid grey
      r = (r - 0.5) * (1 + c.contrast) + 0.5; g = (g - 0.5) * (1 + c.contrast) + 0.5; b = (b - 0.5) * (1 + c.contrast) + 0.5;
      // Saturation and vibrance
      const y = r * LUMA_R + g * LUMA_G + b * LUMA_B;
      const sat = clamp01(Math.max(r, g, b) - Math.min(r, g, b));
      const k = c.saturation + c.vibrance * (1 - sat);
      r = y + (r - y) * k; g = y + (g - y) * k; b = y + (b - y) * k;
      // HSL mixer
      if (hsl) { hsl(r, g, b, tmp); r = tmp[0]; g = tmp[1]; b = tmp[2]; }
      out[0] = r; out[1] = g; out[2] = b;
      return out;
    }

    const neutral = col => {
      const l = col[0] * LUMA_R + col[1] * LUMA_G + col[2] * LUMA_B;
      return [col[0] - l, col[1] - l, col[2] - l];
    };
    // photofilter.finish: split toning, fade, mix (skipped at the neutral values, as there)
    const shAmt = c.shadow_amt * 0.35, sh = neutral(hueToRgb(c.shadow_hue));
    const hiAmt = c.highlight_amt * 0.35, hi = neutral(hueToRgb(c.highlight_hue));
    const f = c.fade * 0.30;
    const kS = c.mix;
    const finishNeutral = !c.shadow_amt && !c.highlight_amt && !c.fade && c.mix === 1;

    function finish(r0, g0, b0, r, g, b, out) {
      if (finishNeutral) { out[0] = r; out[1] = g; out[2] = b; return out; }
      r = clamp01(r); g = clamp01(g); b = clamp01(b);
      // Split toning
      const lum = clamp01(r * LUMA_R + g * LUMA_G + b * LUMA_B);
      if (shAmt) { const a = shAmt * (1 - lum) * (1 - lum); r += a * sh[0]; g += a * sh[1]; b += a * sh[2]; }
      if (hiAmt) { const a = hiAmt * lum * lum; r += a * hi[0]; g += a * hi[1]; b += a * hi[2]; }
      // Fade
      r = clamp01(f + clamp01(r) * (1 - f)); g = clamp01(f + clamp01(g) * (1 - f)); b = clamp01(f + clamp01(b) * (1 - f));
      // Overall strength
      out[0] = r0 + (r - r0) * kS; out[1] = g0 + (g - g0) * kS; out[2] = b0 + (b - b0) * kS;
      return out;
    }

    return { look, finish, controls: c, spatial: !!(c.clarity || c.texture) };
  }

  /** Returns grade(r, g, b, out): every per-pixel step (what a LUT can hold). */
  function makeGrader(p, model) {
    const S = makeStages(p, model), mid = new Float64Array(3);
    return function grade(r, g, b, out) {
      S.look(r, g, b, mid);
      return S.finish(r, g, b, mid[0], mid[1], mid[2], out);
    };
  }

  // scipy.ndimage.gaussian_filter(y, sigma, mode='reflect', truncate=4), separable
  function gaussianBlur(src, w, h, sigma) {
    const rad = Math.floor(4 * sigma + 0.5), k = new Float64Array(2 * rad + 1);
    let sum = 0;
    for (let i = -rad; i <= rad; i++) { k[i + rad] = Math.exp(-0.5 * (i / sigma) * (i / sigma)); sum += k[i + rad]; }
    for (let i = 0; i < k.length; i++) k[i] /= sum;
    const reflect = (i, n) => {              // ... c b a | a b c ... | c b a ...
      const period = 2 * n;
      i = ((i % period) + period) % period;
      return i < n ? i : period - 1 - i;
    };
    const tmp = new Float64Array(w * h), out = new Float64Array(w * h);
    const idx = new Int32Array(Math.max(w, h) + 2 * rad);
    for (let x = -rad; x < w + rad; x++) idx[x + rad] = reflect(x, w);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let a = 0;
        for (let t = 0; t < k.length; t++) a += k[t] * src[row + idx[x + t]];
        tmp[row + x] = a;
      }
    }
    for (let y = -rad; y < h + rad; y++) idx[y + rad] = reflect(y, h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let a = 0;
        for (let t = 0; t < k.length; t++) a += k[t] * tmp[idx[y + t] * w + x];
        out[y * w + x] = a;
      }
    }
    return out;
  }

  // photofilter.apply_detail: clarity and texture on the whole image (rgb: Float64Array of r,g,b)
  function applyDetail(rgb, w, h, c) {
    if (Math.min(w, h) <= 1 || !(c.clarity || c.texture)) return;
    const n = w * h, edge = Math.max(w, h), y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = rgb[i * 3] * LUMA_R + rgb[i * 3 + 1] * LUMA_G + rgb[i * 3 + 2] * LUMA_B;
    for (const [key, scale] of [['clarity', 0.008], ['texture', 0.0012]]) {
      if (!c[key]) continue;
      const blur = gaussianBlur(y, w, h, Math.max(0.5, edge * scale));
      for (let i = 0; i < n; i++) {
        const d = c[key] * (y[i] - blur[i]);
        rgb[i * 3] += d; rgb[i * 3 + 1] += d; rgb[i * 3 + 2] += d;
      }
    }
  }

  // Bake the per-pixel grade into an n^3 table (red fastest), for fast previews.
  function bakeTable(p, model, n, gradeFn) {
    const grade = gradeFn || makeGrader(p, model), px = new Float64Array(3);
    const t = new Float32Array(n * n * n * 3);
    let o = 0;
    for (let bi = 0; bi < n; bi++) for (let gi = 0; gi < n; gi++) for (let ri = 0; ri < n; ri++) {
      grade(ri / (n - 1), gi / (n - 1), bi / (n - 1), px);
      t[o++] = px[0]; t[o++] = px[1]; t[o++] = px[2];
    }
    return t;
  }

  function tableGrader(t, n) {
    const s = (n - 1) / 255, n2 = n * n;
    return function (r8, g8, b8, out) {
      const fr = r8 * s, fg = g8 * s, fb = b8 * s;
      let r0 = fr | 0, g0 = fg | 0, b0 = fb | 0;
      if (r0 > n - 2) r0 = n - 2; if (g0 > n - 2) g0 = n - 2; if (b0 > n - 2) b0 = n - 2;
      const dr = fr - r0, dg = fg - g0, db = fb - b0;
      const i000 = (b0 * n2 + g0 * n + r0) * 3, i100 = i000 + 3, i010 = i000 + n * 3, i110 = i010 + 3;
      const i001 = i000 + n2 * 3, i101 = i001 + 3, i011 = i001 + n * 3, i111 = i011 + 3;
      for (let c = 0; c < 3; c++) {
        const c00 = t[i000 + c] + (t[i100 + c] - t[i000 + c]) * dr;
        const c10 = t[i010 + c] + (t[i110 + c] - t[i010 + c]) * dr;
        const c01 = t[i001 + c] + (t[i101 + c] - t[i001 + c]) * dr;
        const c11 = t[i011 + c] + (t[i111 + c] - t[i011 + c]) * dr;
        const c0 = c00 + (c10 - c00) * dg, c1 = c01 + (c11 - c01) * dg;
        out[c] = c0 + (c1 - c0) * db;
      }
      return out;
    };
  }

  // Vignette shape and grain noise depend only on the image size, so they're cached.
  let fieldCache = { w: 0, h: 0, vig: null, grain: null };

  function fields(w, h) {
    if (fieldCache.w === w && fieldCache.h === h) return fieldCache;
    const vig = new Float32Array(w * h), grain = new Float32Array(w * h);
    // Grain: low-res Gaussian noise scaled up (bilinear), so grain size is relative to the photo.
    const scale = Math.max(1, Math.max(w, h) / 900);
    const sw = Math.max(2, Math.floor(w / scale)), sh = Math.max(2, Math.floor(h / scale));
    const rand = mulberry32(7), S = new Float32Array(sw * sh);
    for (let i = 0; i < S.length; i += 2) {
      const u = Math.max(rand(), 1e-12), v = rand(), rr = Math.sqrt(-2 * Math.log(u));
      S[i] = rr * Math.cos(2 * Math.PI * v);
      if (i + 1 < S.length) S[i + 1] = rr * Math.sin(2 * Math.PI * v);
    }
    const gx0 = new Int32Array(w), gx1 = new Int32Array(w), fx = new Float32Array(w), nx2 = new Float32Array(w);
    for (let x = 0; x < w; x++) {
      let sx = (x + 0.5) * sw / w - 0.5; sx = sx < 0 ? 0 : sx > sw - 1 ? sw - 1 : sx;
      gx0[x] = sx | 0; gx1[x] = Math.min(gx0[x] + 1, sw - 1); fx[x] = sx - gx0[x];
      const nx = (x - w / 2) / (w / 2); nx2[x] = nx * nx;
    }
    for (let y = 0; y < h; y++) {
      let sy = (y + 0.5) * sh / h - 0.5; sy = sy < 0 ? 0 : sy > sh - 1 ? sh - 1 : sy;
      const y0 = sy | 0, y1 = Math.min(y0 + 1, sh - 1), fy = sy - y0;
      const ny = (y - h / 2) / (h / 2), ny2 = ny * ny;
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const top = S[y0 * sw + gx0[x]] * (1 - fx[x]) + S[y0 * sw + gx1[x]] * fx[x];
        const bot = S[y1 * sw + gx0[x]] * (1 - fx[x]) + S[y1 * sw + gx1[x]] * fx[x];
        grain[i] = top * (1 - fy) + bot * fy;
        let e = (Math.sqrt(nx2[x] + ny2) - 0.35) / 0.85;
        e = e < 0 ? 0 : e > 1 ? 1 : e;
        vig[i] = e * Math.sqrt(e);           // e^1.5
      }
    }
    fieldCache = { w, h, vig, grain };
    return fieldCache;
  }

  /**
   * Render RGBA bytes (Uint8ClampedArray, w x h). model = fitted matched look or null (see makeStages).
   * opts.fast = true uses a baked 3D table (for live previews; within ~1/255 of exact).
   */
  function render(src, w, h, p, model, out, opts) {
    out = out || new Uint8ClampedArray(src.length);
    const fast = opts && opts.fast;
    const n = w * h, px = new Float64Array(3);
    const S = makeStages(p, model);
    let perPixel;                       // (j, i, px) -> graded pixel j (RGBA index i) into px
    if (!S.spatial) {
      const exact = fast ? null : makeGrader(p, model);
      const tg = fast ? tableGrader(bakeTable(p, model, 49), 49) : null;
      perPixel = fast ? (j, i, o) => tg(src[i], src[i + 1], src[i + 2], o)
                      : (j, i, o) => exact(src[i] / 255, src[i + 1] / 255, src[i + 2] / 255, o);
    } else {
      // Clarity / texture need the whole image between the look and the finishing steps.
      const tl = fast ? tableGrader(bakeTable(p, model, 49, S.look), 49) : null;
      const mid = new Float64Array(n * 3);
      for (let j = 0, i = 0; j < n; j++, i += 4) {
        if (fast) tl(src[i], src[i + 1], src[i + 2], px);
        else S.look(src[i] / 255, src[i + 1] / 255, src[i + 2] / 255, px);
        mid[j * 3] = px[0]; mid[j * 3 + 1] = px[1]; mid[j * 3 + 2] = px[2];
      }
      applyDetail(mid, w, h, S.controls);
      perPixel = (j, i, o) => S.finish(src[i] / 255, src[i + 1] / 255, src[i + 2] / 255,
                                       mid[j * 3], mid[j * 3 + 1], mid[j * 3 + 2], o);
    }
    const v = p.vignette / 100 * 0.6, g = p.grain / 100 * 0.10;
    const F = (v || g) ? fields(w, h) : null;
    for (let j = 0, i = 0; j < n; j++, i += 4) {
      perPixel(j, i, px);
      let r = px[0], gg = px[1], b = px[2];
      r = r < 0 ? 0 : r > 1 ? 1 : r; gg = gg < 0 ? 0 : gg > 1 ? 1 : gg; b = b < 0 ? 0 : b > 1 ? 1 : b;
      if (v) { const m = 1 - v * F.vig[j]; r *= m; gg *= m; b *= m; }
      if (g) {
        const lum = r * LUMA_R + gg * LUMA_G + b * LUMA_B;
        let mid = 1 - Math.abs(lum - 0.5) * 1.4; mid = mid < 0.3 ? 0.3 : mid;
        const add = F.grain[j] * g * mid;
        r += add; gg += add; b += add;
      }
      out[i] = r * 255; out[i + 1] = gg * 255; out[i + 2] = b * 255; out[i + 3] = 255;
    }
    return out;
  }

  /** A standard .cube 3D LUT (red changes fastest) of the per-pixel part of the filter. */
  function cubeText(title, p, model, size) {
    size = size || 33;
    const grade = makeGrader(p, model), px = new Float64Array(3);
    const lines = [`TITLE "${title}"`, '# Made with Filter Studio', `LUT_3D_SIZE ${size}`,
                   'DOMAIN_MIN 0.0 0.0 0.0', 'DOMAIN_MAX 1.0 1.0 1.0'];
    for (let bi = 0; bi < size; bi++) {
      for (let gi = 0; gi < size; gi++) {
        for (let ri = 0; ri < size; ri++) {
          grade(ri / (size - 1), gi / (size - 1), bi / (size - 1), px);
          lines.push(`${clamp01(px[0]).toFixed(6)} ${clamp01(px[1]).toFixed(6)} ${clamp01(px[2]).toFixed(6)}`);
        }
      }
    }
    return lines.join('\n') + '\n';
  }

  /** The colorful built-in test image (rainbow across, light to dark down, grey ramp below). */
  function sampleImage(w, h) {
    w = w || 900; h = h || 600;
    const out = new Uint8ClampedArray(w * h * 4), topH = Math.floor(h * 0.8);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        let r, g, b;
        if (y < topH) {
          const val = (255 - (215 * y) / Math.max(topH - 1, 1)) / 255, s = 150 / 255;
          const c = hueToRgb((x / (w - 1)) * 360);
          r = val * (1 - s + s * c[0]); g = val * (1 - s + s * c[1]); b = val * (1 - s + s * c[2]);
        } else {
          r = g = b = x / (w - 1);
        }
        out[i] = r * 255; out[i + 1] = g * 255; out[i + 2] = b * 255; out[i + 3] = 255;
      }
    }
    return out;
  }

  /** A CS180 look's settings that have no slider here: tonal zone lifts and the HSL mixer (or null). */
  function lookExtras(look) {
    const zones = (look.controls && look.controls.zones) || [0, 0, 0, 0, 0];
    const hsl = look.hsl || {};
    const extras = {};
    if (zones.some(v => v)) extras.zones = zones.slice();
    if (Object.values(hsl).some(b => b.some(v => v))) extras.hsl = hsl;
    return Object.keys(extras).length ? extras : null;
  }

  /**
   * Settings, reference stats and extras from a CS180 looks/*.json file. Region settings
   * (subject/background) aren't used: like camera.py, the whole photo gets the global grade.
   */
  function fromProjectLook(look) {
    const settings = Object.assign({}, DEFAULTS, fromControls(look.controls || {}));
    return { settings, stats: look.stats.global, extras: lookExtras(look), name: look.name || 'look' };
  }

  global.FilterEngine = {
    DEFAULTS, SLIDERS, MATCH_SLIDERS, HUE_KEYS, PRESETS, FIT_EDGE,
    hueToRgb, rgbToHex, referenceStats, fitModel, makeGrader, render, cubeText, bakeTable,
    sampleImage, fromProjectLook, lookExtras, toControls, fromControls,
    _internal: { pchipOnGrid, fitCurve, GRID, QS, makeStages, gaussianBlur },
  };
})(typeof window !== 'undefined' ? window : globalThis);
