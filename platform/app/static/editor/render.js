// WebGL2 renderer for effect stacks: the browser twin of filters/layers.py.
//
// Same maths as the Python (which renders the official previews on the server):
// layers are composited bottom to top over an opaque photo with
//   out = base + cover * (mode(base, layer) - base)
// using the same blend formulas, the same shrink-then-blur glow, the same
// grain grid and the same vignette / gradient coordinates. Values are sRGB-encoded
// 0..1, as in the Python (no linearisation).

export const MODES = ['normal', 'multiply', 'screen', 'overlay', 'soft_light', 'hard_light',
                      'color_dodge', 'color_burn', 'darken', 'lighten', 'difference'];

// Defaults: the same as layers.py's src_* functions.
export const DEFAULTS = {
  glow: {radius: .03, threshold: .5, intensity: 1},
  blur: {radius: .01},
  mono: {},
  grain: {amount: .12, size: 1.5, mono: true},
  vignette: {amount: .6, radius: .55, softness: .45, color: '#000000'},
  solid: {color: '#ff9900'},
  gradient: {angle: 90, colors: ['#ff7e5f', '#6a3093']},
  image: {},
  paint: {},
};

import {drawMask, normalize} from './facemask.js';
import {applyLens, warpTriangles, isIdentity, mesh} from './lens.js';
import {paintTriangles, paintInfo} from './paint.js';

const INT_UNIFORMS = new Set(['kind', 'mode', 'gn', 'maskMode']);
const MASK_EDGE = 640;          // masks are drawn at up to this size, then feathered on the GPU

const VS = `#version 300 es
in vec2 p; out vec2 uv;
void main() { uv = p * .5 + .5; gl_Position = vec4(p, 0., 1.); }`;

// Lens warp: triangles drawn at their moved (dst) positions, textured from where they were (src).
// Pixel coordinates are cv2's (pixel centres on integers), y down.
const WARP_VS = `#version 300 es
in vec2 dst; in vec2 src; out vec2 uv; uniform vec2 size;
void main() {
  uv = vec2((src.x + .5) / size.x, 1. - (src.y + .5) / size.y);
  gl_Position = vec4((dst.x + .5) / size.x * 2. - 1., 1. - (dst.y + .5) / size.y * 2., 0., 1.);
}`;
const WARP_FS = `#version 300 es
precision highp float; in vec2 uv; out vec4 o; uniform sampler2D t;
void main() { o = vec4(texture(t, uv).rgb, 1.); }`;

// Face paint: the flat-face texture's triangles drawn at their places on the face (facepaint.render).
const PAINT_VS = `#version 300 es
in vec2 pos; in vec2 tuv; out vec2 uv; uniform vec2 size; uniform vec2 tex;
void main() {
  uv = vec2((tuv.x + .5) / tex.x, 1. - (tuv.y + .5) / tex.y);
  gl_Position = vec4((pos.x + .5) / size.x * 2. - 1., 1. - (pos.y + .5) / size.y * 2., 0., 1.);
}`;
const PAINT_FS = `#version 300 es
precision highp float; in vec2 uv; out vec4 o; uniform sampler2D t;
void main() { o = texture(t, uv); }`;      // premultiplied, so soft edges don't darken when sampled

const COPY = `#version 300 es
precision highp float; in vec2 uv; out vec4 o; uniform sampler2D t;
void main() { o = vec4(clamp(texture(t, uv).rgb, 0., 1.), 1.); }`;

// Shrink by k with a box filter (like cv2 INTER_AREA), optionally keeping only the bright parts (glow).
const DOWN = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D t; uniform vec2 texel; uniform float k; uniform float thr;
void main() {
  vec3 acc = vec3(0.);
  for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {
    vec2 off = ((vec2(i, j) + .5) / 4. - .5) * k * texel;
    acc += texture(t, uv + off).rgb;
  }
  acc /= 16.;
  if (thr > 0.) acc = clamp((acc - thr) / max(1. - thr, 1e-3), 0., 1.);
  o = vec4(acc, 1.);
}`;

// Separable Gaussian, radius 4 sigma (as cv2.GaussianBlur picks for float images).
const BLUR = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D t; uniform vec2 dir; uniform float sigma;
void main() {
  int r = min(int(ceil(4. * sigma)), 48);
  vec3 acc = vec3(0.); float wsum = 0.;
  for (int i = -48; i <= 48; i++) {
    if (i < -r || i > r) continue;
    float w = exp(-float(i * i) / (2. * sigma * sigma));
    acc += w * texture(t, uv + float(i) * dir).rgb; wsum += w;
  }
  o = vec4(acc / wsum, 1.);
}`;

// Colour look (look.js / photofilter.py), in three passes like photofilter.render:
// LOOK: the per-pixel look from a baked 3D table; DETAIL: clarity / texture (local contrast, needs blurs);
// FINISH: split toning, fade and mix with the photo before the look, then clipped (as bundle.py does).
const LOOK = `#version 300 es
precision highp float; precision highp sampler3D; in vec2 uv; out vec4 o;
uniform sampler2D t; uniform sampler3D lut; uniform float n;
void main() {
  vec3 c = clamp(texture(t, uv).rgb, 0., 1.);
  o = vec4(texture(lut, (c * (n - 1.) + .5) / n).rgb, 1.);
}`;
const DETAIL = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D a; uniform sampler2D bc; uniform sampler2D bt; uniform float clarity; uniform float fine;
const vec3 L = vec3(.2126, .7152, .0722);
void main() {
  vec3 g = texture(a, uv).rgb;
  float y = dot(g, L), d = 0.;
  if (clarity != 0.) d += clarity * (y - dot(texture(bc, uv).rgb, L));
  if (fine != 0.) d += fine * (y - dot(texture(bt, uv).rgb, L));
  o = vec4(g + d, 1.);
}`;
const FINISH = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D x; uniform sampler2D g;
uniform float shAmt; uniform float hiAmt; uniform vec3 shCol; uniform vec3 hiCol; uniform float fade; uniform float mixAmt;
const vec3 L = vec3(.2126, .7152, .0722);
void main() {
  vec3 base = texture(x, uv).rgb;
  vec3 y = clamp(texture(g, uv).rgb, 0., 1.);
  float l = clamp(dot(y, L), 0., 1.);
  y += shAmt * (1. - l) * (1. - l) * shCol + hiAmt * l * l * hiCol;
  float f = fade * .3;
  y = clamp(f + clamp(y, 0., 1.) * (1. - f), 0., 1.);
  o = vec4(clamp(base + mixAmt * (y - base), 0., 1.), 1.);
}`;

// A hue in degrees -> a fully saturated colour with its brightness removed (photofilter._hue_rgb)
function neutralHue(h) {
  h = (((h % 360) + 360) % 360) / 60;
  const i = Math.floor(h), f = h - i, q = 1 - f;
  const c = [[1, f, 0], [q, 1, 0], [0, 1, f], [0, q, 1], [f, 0, 1], [1, 0, q]][i % 6];
  const l = c[0] * .2126 + c[1] * .7152 + c[2] * .0722;
  return c.map(v => v - l);
}

const BLEND = `#version 300 es
precision highp float; in vec2 uv; out vec4 o;
uniform sampler2D base; uniform sampler2D src; uniform sampler2D img;
uniform int kind; uniform int mode; uniform float opacity; uniform vec2 size;
uniform float intensity; uniform vec3 color;
uniform float vAmount, vRadius, vSoft;
uniform vec3 gcols[8]; uniform int gn; uniform float gAngle; uniform vec2 gRange;
uniform float nAmount, nSize, seed; uniform bool nMono; uniform vec2 nGrid;
uniform vec4 imgXf;
uniform sampler2D mask; uniform int maskMode;   // 0 none, 1 mask, 2 inverted mask

vec3 modef(vec3 b, vec3 s) {
  if (mode == 0) return s;
  if (mode == 1) return b * s;
  if (mode == 2) return b + s - b * s;
  if (mode == 3) return b + (2. * s - 1.) * min(b, 1. - b);
  if (mode == 4) return b + (2. * s - 1.) * mix(sqrt(b) - b, b - b * b, vec3(lessThanEqual(s, vec3(.5))));
  if (mode == 5) return s + (2. * b - 1.) * min(s, 1. - s);
  if (mode == 6) {
    vec3 d = min(vec3(1.), b / max(1. - s, 1e-6));
    d = mix(d, vec3(1.), vec3(greaterThanEqual(s, vec3(1.))));
    return mix(d, vec3(0.), vec3(lessThanEqual(b, vec3(0.))));
  }
  if (mode == 7) {
    vec3 d = 1. - min(vec3(1.), (1. - b) / max(s, 1e-6));
    d = mix(d, vec3(0.), vec3(lessThanEqual(s, vec3(0.))));
    return mix(d, vec3(1.), vec3(greaterThanEqual(b, vec3(1.))));
  }
  if (mode == 8) return min(b, s);
  if (mode == 9) return max(b, s);
  return abs(b - s);
}

float hash(vec3 p) {                          // 0..1
  p = fract(p * vec3(.1031, .1030, .0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.x + p.y) * p.z);
}
float gauss(vec2 cell, float ch) {            // standard normal per grain cell (Box-Muller)
  float u1 = max(hash(vec3(cell, seed * 7.13 + ch * 101.)), 1e-6);
  float u2 = hash(vec3(cell + 17.31, seed * 3.71 + ch * 57.));
  return sqrt(-2. * log(u1)) * cos(6.2831853 * u2);
}
float grain(vec2 pix, float ch) {             // noise on a coarse grid, bilinearly resized (cv2 INTER_LINEAR)
  vec2 q = (pix + .5) * nGrid / size - .5;
  vec2 i = floor(q), f = q - i;
  vec2 lo = clamp(i, vec2(0.), nGrid - 1.), hi = clamp(i + 1., vec2(0.), nGrid - 1.);
  float a = gauss(lo, ch), b = gauss(vec2(hi.x, lo.y), ch);
  float c = gauss(vec2(lo.x, hi.y), ch), d = gauss(hi, ch);
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

void main() {
  vec3 b = texture(base, uv).rgb;
  vec2 pix = vec2(uv.x * size.x, (1. - uv.y) * size.y) - .5;     // image pixel centre, y down
  float m = min(size.x, size.y) / 2.;
  vec2 xy = (pix + .5 - size / 2.) / m;
  vec3 s; float alpha = 1.;
  if (kind == 0) s = clamp(texture(src, uv).rgb * intensity, 0., 1.);
  else if (kind == 7) {                       // face paint (premultiplied)
    vec4 t = texture(src, uv);
    alpha = t.a; s = t.a > 1e-4 ? clamp(t.rgb / t.a, 0., 1.) : vec3(0.);
  }
  else if (kind == 1) s = vec3(dot(b, vec3(.2126, .7152, .0722)));
  else if (kind == 2) s = color;
  else if (kind == 3) {
    float r = length(xy) / length(size / min(size.x, size.y));
    float t = clamp((r - vRadius) / max(vSoft, 1e-3), 0., 1.);
    t = t * t * (3. - 2. * t) * vAmount;
    s = clamp(1. - t + t * color, 0., 1.);
  } else if (kind == 4) {
    float a = radians(gAngle);
    float d = xy.x * cos(a) + xy.y * sin(a);
    float t = clamp((d - gRange.x) / max(gRange.y - gRange.x, 1e-6), 0., 1.) * float(gn - 1);
    int i = min(int(floor(t)), gn - 2);
    s = mix(gcols[i], gcols[i + 1], t - float(i));
  } else if (kind == 5) {
    vec3 n = nMono ? vec3(grain(pix, 0.)) : vec3(grain(pix, 0.), grain(pix, 1.), grain(pix, 2.));
    s = clamp(.5 + n * nAmount, 0., 1.);
  } else {
    vec4 t = texture(img, vec2(uv.x, uv.y) * imgXf.xy + imgXf.zw);
    s = t.rgb; alpha = t.a;
  }
  if (maskMode == 1) alpha *= texture(mask, uv).r;
  else if (maskMode == 2) alpha *= 1. - texture(mask, uv).r;
  o = vec4(clamp(b + opacity * alpha * (modef(b, s) - b), 0., 1.), 1.);
}`;

export function hexToRgb(c) {
  if (Array.isArray(c)) { const v = c.map(Number); const k = Math.max(...v) > 1 ? 255 : 1; return v.map(x => x / k); }
  const h = c.replace('#', '');
  return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
}

export class StackRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {preserveDrawingBuffer: true, premultipliedAlpha: false});
    if (!gl) throw new Error('This browser has no WebGL2.');
    this.gl = gl;
    this.float = !!gl.getExtension('EXT_color_buffer_float');
    gl.getExtension('OES_texture_float_linear');
    this.progs = {copy: this.program(COPY), down: this.program(DOWN), blur: this.program(BLUR),
                  blend: this.program(BLEND), warp: this.program(WARP_FS, WARP_VS, ['dst', 'src']),
                  look: this.program(LOOK), detail: this.program(DETAIL), finish: this.program(FINISH),
                  paint: this.program(PAINT_FS, PAINT_VS, ['pos', 'tuv'])};
    this.warpVao = gl.createVertexArray();
    this.warpBufs = [gl.createBuffer(), gl.createBuffer()];
    gl.bindVertexArray(this.warpVao);
    this.warpBufs.forEach((b, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 2, gl.FLOAT, false, 0, 0);
    });
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    this.targets = new Map();       // "w x h x slot" -> {tex, fbo}
    this.images = new WeakMap();    // layer image element -> texture
    this.photo = null;
    this.look = null;               // {stage, tex} (setLook)
  }

  // The colour look: a stage from look.js's lookStage(), or null for none.
  setLook(stage) {
    const gl = this.gl;
    if (!stage) { this.look = null; return; }
    if (!this.lutTex) this.lutTex = gl.createTexture();
    if (!this.look || this.look.stage.table !== stage.table) {
      gl.bindTexture(gl.TEXTURE_3D, this.lutTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGB16F, stage.n, stage.n, stage.n, 0, gl.RGB, gl.FLOAT, stage.table);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                            [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
                            [gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE]])
        gl.texParameteri(gl.TEXTURE_3D, k, v);
    }
    this.look = {stage};
  }

  // cur -> (look, clarity / texture, finish) -> returns the target holding the result ('B' slot).
  lookPass(cur, w, h) {
    const gl = this.gl, {stage} = this.look, c = stage.controls;
    const graded = this.target(w, h, 'L1');
    gl.useProgram(this.progs.look.p);
    gl.activeTexture(gl.TEXTURE0);                     // the table on unit 0, the image on unit 1
    gl.bindTexture(gl.TEXTURE_3D, this.lutTex);
    gl.uniform1i(this.progs.look.u.lut, 0);
    this.pass(this.progs.look, graded, {n: stage.n}, {t: cur.tex}, 1);
    let g = graded;
    if (c.clarity || c.texture) {
      const edge = Math.max(w, h), t = {a: graded.tex, bc: graded.tex, bt: graded.tex};
      if (c.clarity) t.bc = this.blurred(graded.tex, w, h, Math.max(.5, edge * .008), 0, 'clar').tex;
      if (c.texture) t.bt = this.blurred(graded.tex, w, h, Math.max(.5, edge * .0012), 0, 'fine').tex;
      g = this.target(w, h, 'L2');
      this.pass(this.progs.detail, g, {clarity: c.clarity, fine: c.texture}, t);
    }
    const out = this.target(w, h, 'B');
    this.pass(this.progs.finish, out, {shAmt: c.shadow_amt * .35, hiAmt: c.highlight_amt * .35,
      shCol: neutralHue(c.shadow_hue), hiCol: neutralHue(c.highlight_hue), fade: c.fade, mixAmt: c.mix},
      {x: cur.tex, g: g.tex});
    return out;
  }

  program(fs, vs = VS, attribs = ['p']) {
    const gl = this.gl;
    const sh = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    attribs.forEach((a, i) => gl.bindAttribLocation(p, i, a));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const name = gl.getActiveUniform(p, i).name.replace('[0]', '');
      u[name] = gl.getUniformLocation(p, name);
    }
    return {p, u};
  }

  texture(w, h, float) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    if (float) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                          [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
      gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  }

  target(w, h, slot) {
    const key = `${w}x${h}x${slot}`;
    if (!this.targets.has(key)) {
      const gl = this.gl;
      const tex = this.texture(w, h, this.float);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      this.targets.set(key, {tex, fbo, w, h});
    }
    return this.targets.get(key);
  }

  upload(source) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, source);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                          [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
      gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  }

  // A photo, or a video frame (reuses the texture: call it every frame).
  setPhoto(img) {
    const w = img.videoWidth || img.naturalWidth || img.width, h = img.videoHeight || img.naturalHeight || img.height;
    const gl = this.gl;
    if (this.photo && img instanceof HTMLVideoElement && this.photo.video) {
      gl.bindTexture(gl.TEXTURE_2D, this.photo.tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
    } else {
      if (this.photo) gl.deleteTexture(this.photo.tex);
      this.photo = {tex: this.upload(img), video: img instanceof HTMLVideoElement};
    }
    this.photo.w = w; this.photo.h = h;
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
  }

  pass(prog, out, uniforms, textures, firstUnit = 0) {
    const gl = this.gl;
    gl.useProgram(prog.p);
    gl.bindFramebuffer(gl.FRAMEBUFFER, out ? out.fbo : null);
    gl.viewport(0, 0, out ? out.w : this.canvas.width, out ? out.h : this.canvas.height);
    let unit = firstUnit;
    for (const [name, tex] of Object.entries(textures)) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(prog.u[name], unit++);
    }
    for (const [name, v] of Object.entries(uniforms)) {
      const loc = prog.u[name];
      if (loc == null) continue;
      if (typeof v === 'boolean') gl.uniform1i(loc, v ? 1 : 0);
      else if (INT_UNIFORMS.has(name)) gl.uniform1i(loc, v);
      else if (typeof v === 'number') gl.uniform1f(loc, v);
      else if (v.length === 2) gl.uniform2fv(loc, v);
      else if (v.length === 3) gl.uniform3fv(loc, v);
      else if (v.length === 4) gl.uniform4fv(loc, v);
      else gl.uniform3fv(loc, v);
    }
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // Shrink-then-blur, as layers.py does: k = max(1, sigma / 3); shrink only if k > 1.5. -> {tex}
  blurred(srcTex, w, h, sigma, thr, slot = 'blur') {
    const k = Math.max(1, sigma / 3);
    const shrink = k >= 1.5;
    const sw = shrink ? Math.max(1, Math.round(w / k)) : w, sh = shrink ? Math.max(1, Math.round(h / k)) : h;
    const a = this.target(sw, sh, slot + 'A'), b = this.target(sw, sh, slot + 'B');
    this.pass(this.progs.down, a, {texel: [1 / w, 1 / h], k: shrink ? w / sw : 1, thr: thr || 0}, {t: srcTex});
    const s = sigma * sw / w;
    if (s <= .3) return a;
    this.pass(this.progs.blur, b, {dir: [1 / sw, 0], sigma: s}, {t: a.tex});
    this.pass(this.progs.blur, a, {dir: [0, 1 / sh], sigma: s}, {t: b.tex});
    return a;
  }

  // A paint layer's texture (layer._canvas, re-uploaded when layer._version changes)
  paintTexture(L) {
    const gl = this.gl;
    if (!L._canvas) return null;
    if (!L._tex || L._texVersion !== L._version) {
      if (!L._tex) L._tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, L._tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, L._canvas);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                            [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
        gl.texParameteri(gl.TEXTURE_2D, k, v);
      L._texVersion = L._version;
    }
    return L._tex;
  }

  // Draw a paint layer onto the face into a transparent target -> its texture
  paintPass(L, face, w, h) {
    const gl = this.gl, tex = this.paintTexture(L), info = paintInfo();
    if (!tex || !info) return null;
    const out = this.target(w, h, 'paint');
    gl.bindFramebuffer(gl.FRAMEBUFFER, out.fbo);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const tris = paintTriangles(face, mesh().groups.oval);
    if (!tris.pos.length) return out;
    const prog = this.progs.paint;
    gl.useProgram(prog.p);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(prog.u.t, 0);
    gl.uniform2fv(prog.u.size, [w, h]);
    gl.uniform2fv(prog.u.tex, [info.tex_w, info.tex_h]);
    gl.bindVertexArray(this.warpVao);                     // same two-attribute layout as the warp
    [tris.pos, tris.uv].forEach((data, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.warpBufs[i]);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    });
    gl.drawArrays(gl.TRIANGLES, 0, tris.pos.length / 2);
    return out;
  }

  // A face-masked layer's coverage -> {tex, invert}, or null to skip the layer, or 'all' (no face, inverted).
  maskFor(spec, face, w, h) {
    if (!face) return normalize(spec).invert ? 'all' : null;
    const s = Math.min(1, MASK_EDGE / Math.max(w, h));
    const mw = Math.max(1, Math.round(w * s)), mh = Math.max(1, Math.round(h * s));
    this.maskCanvas = this.maskCanvas || document.createElement('canvas');
    const {sigma, invert} = drawMask(this.maskCanvas, face, spec, mw, mh, s);
    const gl = this.gl;
    if (!this.maskTex) this.maskTex = this.upload(this.maskCanvas);
    else {
      gl.bindTexture(gl.TEXTURE_2D, this.maskTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, this.maskCanvas);
    }
    return {tex: this.blurred(this.maskTex, mw, mh, sigma, 0, 'mask').tex, invert};
  }

  imageTexture(layer) {
    const el = layer._img;
    if (!el || !el.complete || !el.naturalWidth) return null;
    if (!this.images.has(el)) this.images.set(el, this.upload(el));
    return this.images.get(el);
  }

  // layers: [{type, blend, opacity, visible, ...params}]; draws the result on the canvas.
  warp(out, tex, w, h, tris) {
    const gl = this.gl;
    gl.useProgram(this.progs.warp.p);
    gl.bindFramebuffer(gl.FRAMEBUFFER, out.fbo);
    gl.viewport(0, 0, w, h);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(this.progs.warp.u.t, 0);
    gl.uniform2fv(this.progs.warp.u.size, [w, h]);
    gl.bindVertexArray(this.warpVao);
    [tris.dst, tris.src].forEach((data, i) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.warpBufs[i]);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    });
    gl.drawArrays(gl.TRIANGLES, 0, tris.dst.length / 2);
  }

  // face: the photo's 478 face landmarks in pixels (or null). lens: applied first (needs a face); masks
  // then follow the moved landmarks. Returns the landmarks after the lens (or null).
  render(layers, {before = false, seed = 1, face = null, lens = null} = {}) {
    if (!this.photo) return null;
    const {w, h, tex} = this.photo;
    const size = [w, h];
    let cur = this.target(w, h, 'A'), other = this.target(w, h, 'B');
    this.pass(this.progs.copy, cur, {}, {t: tex});
    if (face && !before && !isIdentity(lens)) {
      const moved = applyLens(face, lens);
      const tris = warpTriangles(face, moved);
      if (tris) this.warp(cur, tex, w, h, tris);
      face = moved;
    }
    if (!before && this.look) {                          // lens, then look, then layers (as bundle.py)
      const out = this.lookPass(cur, w, h);
      [cur, other] = [out, cur];
    }
    if (!before) for (const L of layers) {
      if (L.visible === false || !(L.opacity > 0)) continue;
      const P = {...DEFAULTS[L.type], ...L};
      const u = {mode: Math.max(0, MODES.indexOf(L.blend || 'normal')), opacity: Math.min(1, P.opacity), size,
                 intensity: 1, seed};
      const t = {base: cur.tex, src: cur.tex, img: cur.tex, mask: cur.tex};
      u.maskMode = 0;
      if (L.mask) {
        const m = this.maskFor(L.mask, face, w, h);
        if (m === null) continue;                          // no face: masked layer skipped (as layers.py)
        if (m !== 'all') { t.mask = m.tex; u.maskMode = m.invert ? 2 : 1; }
      }
      if (L.type === 'glow' || L.type === 'blur') {
        const sigma = P.radius * Math.max(w, h);
        if (L.type === 'blur' && sigma <= .3) continue;
        t.src = this.blurred(cur.tex, w, h, sigma, L.type === 'glow' ? P.threshold : 0).tex;
        u.kind = 0; u.intensity = L.type === 'glow' ? P.intensity : 1;
      } else if (L.type === 'mono') u.kind = 1;
      else if (L.type === 'solid') { u.kind = 2; u.color = hexToRgb(P.color); }
      else if (L.type === 'vignette') {
        Object.assign(u, {kind: 3, color: hexToRgb(P.color), vAmount: P.amount, vRadius: P.radius, vSoft: P.softness});
      } else if (L.type === 'gradient') {
        const cols = P.colors.slice(0, 8).map(hexToRgb);
        const m = Math.min(w, h) / 2, a = P.angle * Math.PI / 180;
        const xs = [(.5 - w / 2) / m, (w - .5 - w / 2) / m], ys = [(.5 - h / 2) / m, (h - .5 - h / 2) / m];
        const ds = xs.flatMap(x => ys.map(y => x * Math.cos(a) + y * Math.sin(a)));
        const flat = new Float32Array(24); cols.forEach((c, i) => flat.set(c, i * 3));
        Object.assign(u, {kind: 4, gcols: flat, gn: cols.length, gAngle: P.angle,
                          gRange: [Math.min(...ds), Math.max(...ds)]});
      } else if (L.type === 'grain') {
        const s = Math.max(1, P.size);
        Object.assign(u, {kind: 5, nAmount: P.amount, nSize: s, nMono: P.mono !== false,
                          nGrid: [Math.max(1, Math.round(w / s)), Math.max(1, Math.round(h / s))]});
      } else if (L.type === 'paint') {
        if (!face) continue;                               // paint needs a face (as layers.py)
        const pt = this.paintPass(L, face, w, h);
        if (!pt) continue;
        u.kind = 7; t.src = pt.tex;
      } else if (L.type === 'image') {
        const it = this.imageTexture(L);
        if (!it) continue;
        const iw = L._img.naturalWidth, ih = L._img.naturalHeight;
        const sc = Math.max(w / iw, h / ih);                 // cover, centred (as layers.py)
        const fx = w / (iw * sc), fy = h / (ih * sc);
        Object.assign(u, {kind: 6, imgXf: [fx, fy, (1 - fx) / 2, (1 - fy) / 2]});
        t.img = it;
      } else continue;
      this.pass(this.progs.blend, other, u, t);
      [cur, other] = [other, cur];
    }
    this.pass(this.progs.copy, null, {}, {t: cur.tex});
    return face;
  }
}
