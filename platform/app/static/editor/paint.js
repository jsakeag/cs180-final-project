// Face paint: the browser twin of filters/facepaint.py.
// Paint lives in a texture laid out on a fixed frontal "flat face" (the mesh plus two rings of points
// around the face oval, so paint can go past the face). The flat face's triangulation is fixed
// (paint.json, exported from the Python); each frame the same triangles are mapped onto the face,
// and triangles that flip (the far side of a turned face) aren't drawn.
let P = null;
export async function loadPaint() {
  if (!P) {
    P = await (await fetch('/static/editor/paint.json')).json();
    const uv = P.uv_px;
    P.uvArea = P.tris.map(([a, b, c]) => area(uv[a], uv[b], uv[c]));
    P.ring = P.tris.map(t => t.some(i => i >= P.n_face));      // triangles that use a ring point
  }
  return P;
}
export const paintInfo = () => P;

function area(a, b, c) { return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]); }

// Landmarks + rings around the face oval (facepaint.with_rings); `oval` is the oval's landmark indices.
export function withRings(pts, oval) {
  const o = oval.map(i => pts[i]);
  const c = [o.reduce((s, p) => s + p[0], 0) / o.length, o.reduce((s, p) => s + p[1], 0) / o.length];
  return pts.concat(...P.ring_scales.map(k => o.map(p => [c[0] + k * (p[0] - c[0]), c[1] + k * (p[1] - c[1])])));
}

// The triangles facing the camera, ring triangles first (so the face's own win where they overlap).
function frontTriangles(F) {
  const ring = [], face = [];
  P.tris.forEach((t, k) => {
    const a = area(F[t[0]], F[t[1]], F[t[2]]);
    if (Math.sign(a) === Math.sign(P.uvArea[k]) && Math.abs(a) > 1e-3) (P.ring[k] ? ring : face).push(k);
  });
  return ring.concat(face);
}

// -> {pos: frame pixel positions, uv: texture pixel positions} for drawing, 3 vertices per triangle
export function paintTriangles(pts, oval) {
  const F = withRings(pts, oval), ks = frontTriangles(F);
  const pos = new Float32Array(ks.length * 6), uv = new Float32Array(ks.length * 6);
  ks.forEach((k, n) => P.tris[k].forEach((i, j) => {
    pos[6 * n + 2 * j] = F[i][0]; pos[6 * n + 2 * j + 1] = F[i][1];
    uv[6 * n + 2 * j] = P.uv_px[i][0]; uv[6 * n + 2 * j + 1] = P.uv_px[i][1];
  }));
  return {pos, uv};
}

// A frame pixel -> texture pixel (facepaint.frame_to_uv), or null off the painted area
export function frameToUV(pts, oval, [x, y]) {
  const F = withRings(pts, oval);
  for (const k of frontTriangles(F)) {
    const [a, b, c] = P.tris[k].map(i => F[i]);
    const d = area(a, b, c);
    const l1 = area([x, y], b, c) / d, l2 = area(a, [x, y], c) / d, l3 = 1 - l1 - l2;
    if (l1 >= 0 && l2 >= 0 && l3 >= 0) {
      const [ua, ub, uc] = P.tris[k].map(i => P.uv_px[i]);
      return [l1 * ua[0] + l2 * ub[0] + l3 * uc[0], l1 * ua[1] + l2 * ub[1] + l3 * uc[1]];
    }
  }
  return null;
}

// Paint (or erase) a soft round brush from uv0 to uv1 into ImageData (straight RGBA), in place.
// facepaint.stroke: brush = smoothstep((1 - dist) / (1 - hardness)), painted over what's there.
export function stroke(img, uv0, uv1, radius, color, erase = false, hardness = .6) {
  const r = Math.max(radius, 1), W = img.width, H = img.height, d = img.data;
  const x0 = Math.max(0, Math.floor(Math.min(uv0[0], uv1[0]) - r - 2)), x1 = Math.min(W, Math.ceil(Math.max(uv0[0], uv1[0]) + r + 2));
  const y0 = Math.max(0, Math.floor(Math.min(uv0[1], uv1[1]) - r - 2)), y1 = Math.min(H, Math.ceil(Math.max(uv0[1], uv1[1]) + r + 2));
  const dx = uv1[0] - uv0[0], dy = uv1[1] - uv0[1], dd = Math.max(dx * dx + dy * dy, 1e-6);
  const inner = Math.min(hardness, .99);
  for (let Y = y0; Y < y1; Y++) for (let X = x0; X < x1; X++) {
    const t = Math.min(1, Math.max(0, ((X - uv0[0]) * dx + (Y - uv0[1]) * dy) / dd));
    const dist = Math.hypot(X - (uv0[0] + t * dx), Y - (uv0[1] + t * dy)) / r;
    let b = Math.min(1, Math.max(0, (1 - dist) / (1 - inner)));
    if (b <= 0) continue;
    b = b * b * (3 - 2 * b);
    const i = 4 * (Y * W + X), aOld = d[i + 3] / 255;
    if (erase) { d[i + 3] = Math.round(255 * aOld * (1 - b)); continue; }
    const a = b + aOld * (1 - b);
    for (let ch = 0; ch < 3; ch++) d[i + ch] = Math.round((color[ch] * 255 * b + d[i + ch] * aOld * (1 - b)) / a);
    d[i + 3] = Math.round(255 * a);
  }
}
