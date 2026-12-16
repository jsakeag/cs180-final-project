// Face lenses: the browser twin of filters/facemesh.py (face coordinates, lens ops, warp triangles).
// Face coordinates: origin between the eyes, x along the eye line, y towards the chin, unit = eye
// distance, so a lens follows the face. A lens = parametric ops + per-vertex offsets (dragging).
import Delaunator from '/static/vendor/delaunator.js';

export const N = 478;
export const MAX_OFFSET = 2;     // face units (eye distances); the server's limit (bundle.py)
let M = null;
export async function loadMesh() {
  if (!M) M = await (await fetch('/static/editor/mesh.json')).json();
  return M;
}
export const mesh = () => M;
export const PRESET_NAMES = () => Object.keys(M.presets);

export function newLens(name = 'none') {
  return {name, ops: JSON.parse(JSON.stringify(M.presets[name] || [])), offsets: new Float32Array(N * 2)};
}

const meanOf = (pts, idx) => {
  let x = 0, y = 0;
  for (const i of idx) { x += pts[i][0]; y += pts[i][1]; }
  return [x / idx.length, y / idx.length];
};

// -> {o: origin, ex, ey}: pixel = o + fx * ex + fy * ey
export function faceFrame(pts) {
  const r = meanOf(pts, M.groups.right_eye), l = meanOf(pts, M.groups.left_eye);
  const o = [(r[0] + l[0]) / 2, (r[1] + l[1]) / 2];
  const ex = [l[0] - r[0], l[1] - r[1]];
  let ey = [-ex[1], ex[0]];
  const c = pts[M.chin];
  if (ey[0] * (c[0] - o[0]) + ey[1] * (c[1] - o[1]) < 0) ey = [-ey[0], -ey[1]];
  return {o, ex, ey};
}

export function toFace(pts, F) {
  const det = F.ex[0] * F.ey[1] - F.ey[0] * F.ex[1];
  return pts.map(([x, y]) => {
    const dx = x - F.o[0], dy = y - F.o[1];
    return [(dx * F.ey[1] - F.ey[0] * dy) / det, (F.ex[0] * dy - dx * F.ex[1]) / det];
  });
}

export function toPixels(f, F) {
  return f.map(([a, b]) => [F.o[0] + a * F.ex[0] + b * F.ey[0], F.o[1] + a * F.ex[1] + b * F.ey[1]]);
}

// A pixel displacement -> face units (for dragging)
export function pixelsToFace(d, F) {
  const det = F.ex[0] * F.ey[1] - F.ey[0] * F.ex[1];
  return [(d[0] * F.ey[1] - F.ey[0] * d[1]) / det, (F.ex[0] * d[1] - d[0] * F.ex[1]) / det];
}

function center(f, at) {
  return typeof at === 'string' ? meanOf(f, M.groups[at]) : meanOf(f, [].concat(at));
}

// Parametric ops on face-coordinate landmarks f -> offsets (facemesh.eval_ops)
export function evalOps(f, ops) {
  const off = f.map(() => [0, 0]);
  for (const op of ops) {
    if (op.type === 'bulge') {
      for (const at of typeof op.at === 'string' ? [op.at] : [].concat(op.at)) {
        const c = center(f, at), r2 = 2 * op.radius * op.radius;
        f.forEach((p, i) => {
          const dx = p[0] - c[0], dy = p[1] - c[1], w = Math.exp(-(dx * dx + dy * dy) / r2) * op.amount;
          off[i][0] += w * dx; off[i][1] += w * dy;
        });
      }
    } else if (op.type === 'move') {
      for (const j of op.at) {
        const r2 = 2 * op.radius * op.radius;
        f.forEach((p, i) => {
          const dx = p[0] - f[j][0], dy = p[1] - f[j][1], w = Math.exp(-(dx * dx + dy * dy) / r2);
          off[i][0] += w * op.by[0]; off[i][1] += w * op.by[1];
        });
      }
    } else if (op.type === 'squeeze') {
      const y0 = f[M.nose_tip][1], y1 = f[M.chin][1];
      f.forEach((p, i) => {
        let t = Math.min(1, Math.max(0, (p[1] - y0) / Math.max(y1 - y0, 1e-6)));
        t = t * t * (3 - 2 * t);
        off[i][0] -= op.amount * p[0] * t;
      });
    } else if (op.type === 'stretch') {
      f.forEach((p, i) => { off[i][0] += p[0] * op.by[0]; off[i][1] += p[1] * op.by[1]; });
    } else if (op.type === 'swirl') {        // twist around a point (facemesh.eval_ops)
      for (const at of typeof op.at === 'string' ? [op.at] : [].concat(op.at)) {
        const c = center(f, at), r2 = 2 * op.radius * op.radius;
        f.forEach((p, i) => {
          const dx = p[0] - c[0], dy = p[1] - c[1], a = op.amount * Math.exp(-(dx * dx + dy * dy) / r2);
          const cos = Math.cos(a), sin = Math.sin(a);
          off[i][0] += cos * dx - sin * dy - dx; off[i][1] += sin * dx + cos * dy - dy;
        });
      }
    }
  }
  return off;
}

// Landmark pixels -> moved landmark pixels (facemesh.apply_lens)
export function applyLens(pts, lens) {
  const F = faceFrame(pts), f = toFace(pts, F), off = evalOps(f, lens.ops);
  return toPixels(f.map((p, i) => [p[0] + off[i][0] + lens.offsets[2 * i], p[1] + off[i][1] + lens.offsets[2 * i + 1]]), F);
}

export function isIdentity(lens) {
  return !lens || (!lens.ops.length && !lens.offsets.some(v => v !== 0));
}

function ring(pts) {
  const oval = M.groups.oval.map(i => pts[i]);
  const c = meanOf(oval, oval.map((_, i) => i));
  return M.ring_scales.flatMap(s => oval.map(p => [c[0] + s * (p[0] - c[0]), c[1] + s * (p[1] - c[1])]));
}

// Warp triangles (facemesh.warp): Delaunay of the moved points + fixed rings around the face.
// -> {dst: Float32Array of triangle vertex positions, src: matching source positions} or null (no move)
export function warpTriangles(src, dst) {
  let moved = 0;
  for (let i = 0; i < src.length; i++) moved = Math.max(moved, Math.abs(dst[i][0] - src[i][0]), Math.abs(dst[i][1] - src[i][1]));
  if (moved < .25) return null;
  const r = ring(src);
  const S = src.concat(r), D = dst.concat(r);
  const tri = Delaunator.from(D).triangles;
  const d = new Float32Array(tri.length * 2), s = new Float32Array(tri.length * 2);
  for (let k = 0; k < tri.length; k++) {
    d[2 * k] = D[tri[k]][0]; d[2 * k + 1] = D[tri[k]][1];
    s[2 * k] = S[tri[k]][0]; s[2 * k + 1] = S[tri[k]][1];
  }
  return {dst: d, src: s};
}

// Dragging a vertex moves its neighbours with a Gaussian falloff (brush, face units), as camera.py.
export function drag(lens, pts, i, deltaPx, brush) {
  const F = faceFrame(pts), f = toFace(pts, F), d = pixelsToFace(deltaPx, F), r2 = 2 * brush * brush;
  f.forEach((p, j) => {
    const dx = p[0] - f[i][0], dy = p[1] - f[i][1], w = Math.exp(-(dx * dx + dy * dy) / r2);
    const c = v => Math.max(-MAX_OFFSET, Math.min(MAX_OFFSET, v));
    lens.offsets[2 * j] = c(lens.offsets[2 * j] + w * d[0]);
    lens.offsets[2 * j + 1] = c(lens.offsets[2 * j + 1] + w * d[1]);
  });
}

// Edit-the-mesh brushes (the notebook's liquify stamps): a bulge, pinch or swirl centred where you click, with the
// brush's size, added to the lens's own offsets (so the server needs nothing new and Amount leaves them alone).
const STAMP = {bulge: .45, pinch: -.3, swirl: .9};
export function stamp(lens, pts, at, kind, brush) {
  const F = faceFrame(pts), f = toFace(pts, F), [c] = toFace([at], F), r2 = 2 * brush * brush, k = STAMP[kind];
  const clip = v => Math.max(-MAX_OFFSET, Math.min(MAX_OFFSET, v));
  f.forEach((p, j) => {
    const dx = p[0] - c[0], dy = p[1] - c[1], w = Math.exp(-(dx * dx + dy * dy) / r2);
    let mx, my;
    if (kind === 'swirl') { const a = k * w, cos = Math.cos(a), sin = Math.sin(a); mx = cos * dx - sin * dy - dx; my = sin * dx + cos * dy - dy; }
    else { mx = k * w * dx; my = k * w * dy; }
    lens.offsets[2 * j] = clip(lens.offsets[2 * j] + mx);
    lens.offsets[2 * j + 1] = clip(lens.offsets[2 * j + 1] + my);
  });
}

export function faceScale(pts) {
  const l = meanOf(pts, M.groups.left_eye), r = meanOf(pts, M.groups.right_eye);
  return Math.hypot(l[0] - r[0], l[1] - r[1]);
}

// For the bundle: facemesh's lens JSON (offsets null when untouched)
export function lensJSON(lens) {
  const any = lens.offsets.some(v => v !== 0);
  const num = v => (Number.isFinite(v) ? +Math.max(-MAX_OFFSET, Math.min(MAX_OFFSET, v)).toFixed(5) : 0);
  const offsets = any ? Array.from({length: N}, (_, i) => [num(lens.offsets[2 * i]), num(lens.offsets[2 * i + 1])]) : null;
  return {format: 'facelens-1', name: lens.name, ops: lens.ops, offsets};
}
export function lensFrom(json) {
  const L = newLens('none');
  L.name = json.name || 'lens';
  L.ops = JSON.parse(JSON.stringify(json.ops || []));
  if (json.offsets) json.offsets.forEach(([a, b], i) => { L.offsets[2 * i] = a; L.offsets[2 * i + 1] = b; });
  return L;
}
