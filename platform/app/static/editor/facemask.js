// Face region masks: the browser twin of filters/facemask.py.
// Outlines come from face_regions.json (exported from the Python). Regions are filled on a canvas;
// grow / shrink are done by stroking the outlines with a round pen (dilation / erosion of the
// shapes), and the feather blur is done on the GPU by the renderer.

let R = null;
export async function loadRegions() {
  if (!R) R = await (await fetch('/static/editor/face_regions.json')).json();
  return R;
}
export function regionNames() { return R ? Object.keys(R.regions) : []; }

const mean = pts => pts.reduce((a, p) => [a[0] + p[0], a[1] + p[1]], [0, 0]).map(v => v / pts.length);

export function faceScale(pts) {
  const l = mean(R.eyes.left.map(i => pts[i])), r = mean(R.eyes.right.map(i => pts[i]));
  return Math.hypot(l[0] - r[0], l[1] - r[1]);
}

function hull(points) {                       // convex hull, monotone chain
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo.at(-2), lo.at(-1), q) <= 0) lo.pop(); lo.push(q); }
  for (const q of p.reverse()) { while (up.length >= 2 && cross(up.at(-2), up.at(-1), q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

function polygon(pts, name) {
  let idx = R.outlines[name];
  if (Array.isArray(idx[0])) {                // brow: two arcs joined end to end
    let [a, b] = idx;
    const d = (i, j) => Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]);
    if (d(a.at(-1), b[0]) > d(a.at(-1), b.at(-1))) b = [...b].reverse();
    idx = a.concat(b);
  }
  const poly = idx.map(i => pts[i]);
  return R.hull.includes(name) ? hull(poly) : poly;
}

function shape(ctx, pts, name) {
  ctx.beginPath();
  if (name in R.irises) {
    const c = R.irises[name], ring = R.iris_pts[String(c)];
    const r = ring.reduce((s, i) => s + Math.hypot(pts[i][0] - pts[c][0], pts[i][1] - pts[c][1]), 0) / ring.length;
    ctx.arc(pts[c][0], pts[c][1], r, 0, 2 * Math.PI);
  } else {
    polygon(pts, name).forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
  }
}

export function normalize(spec) {
  if (typeof spec === 'string') spec = {face: spec};
  let face = Array.isArray(spec.face) ? spec.face : [spec.face];
  let invert = !!spec.invert;
  if (face.length === 1 && face[0] === 'background') { face = ['face']; invert = !invert; }  // as facemask.parse
  return {face, feather: spec.feather ?? R.default_feather, grow: spec.grow ?? 0, invert};
}

// Draw the (unfeathered) region into canvas (size w x h, the image scaled by s). -> sigma in canvas px
export function drawMask(canvas, pts, spec, w, h, s) {
  const S = normalize(spec);
  const ctx = canvas.getContext('2d');
  canvas.width = w; canvas.height = h;
  ctx.setTransform(s, 0, 0, s, s * .5, s * .5);     // cv2 puts pixel centres on integers
  ctx.fillStyle = '#000';                             // opaque black, white = covered: the coverage lives in RGB
  ctx.fillRect(-1, -1, w / s + 2, h / s + 2);
  const scale = faceScale(pts), grow = S.grow * scale;
  const added = S.face.flatMap(n => R.regions[n].add);
  const cut = S.face.flatMap(n => R.regions[n].cut).filter(o => !added.includes(o));
  ctx.lineJoin = 'round';
  ctx.fillStyle = ctx.strokeStyle = '#fff';
  for (const o of added) {
    shape(ctx, pts, o); ctx.fill();
    if (grow > 0) { ctx.lineWidth = 2 * grow; ctx.stroke(); }
  }
  ctx.fillStyle = ctx.strokeStyle = '#000';
  for (const o of cut) {
    shape(ctx, pts, o); ctx.fill();
    if (grow < 0) { ctx.lineWidth = -2 * grow; ctx.stroke(); }    // cut-outs grow when the region shrinks
  }
  if (grow < 0) {                                                // shrink: erase a band around the region
    ctx.lineWidth = -2 * grow;
    for (const o of added) { shape(ctx, pts, o); ctx.stroke(); }
  }
  return {sigma: Math.max(S.feather, 0) * scale * s, invert: S.invert};
}
