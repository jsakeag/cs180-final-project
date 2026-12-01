"""Face paint: paint on a face texture that follows the face, like a lens.

Paint lives in a texture laid out on a fixed, frontal "flat face": the 478
mesh landmarks in face coordinates (face_uv.npy; a frontal Kodak face, made
left-right symmetric), plus two rings of points around the face oval so paint
can extend past the face (ears, hair). The flat face is Delaunay-triangulated
once; each frame the same triangles are mapped affinely onto the face
(piecewise-affine warp, as in CS180's face morphing). Keeping the triangles
fixed means a turned face compresses the paint rather than folding it, and
triangles that flip are on the far side and are not drawn. Painting maps the
mouse position back to the texture the same way.

Textures are RGBA PNGs (paints/*.png); the alpha is where the paint is.
"""
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay

import facemesh as fm

HERE = Path(__file__).parent
PAINT_DIR = HERE / 'paints'
UV = np.load(HERE / 'face_uv.npy')               # (478, 2) flat face, face units
RING_SCALES = (1.35, 1.8)                         # rings around the face oval, so paint can go past the face
PX_PER_UNIT = 256                                 # texture resolution: pixels per eye distance
GRID_STEP = 2                                     # map computed every GRID_STEP frame px, then upsampled


def with_rings(pts):
    """Landmarks + rings of points around the face oval (same construction on the flat face and the frame)."""
    oval = pts[fm.GROUPS['oval']]
    c = oval.mean(0)
    return np.concatenate([pts] + [c + k * (oval - c) for k in RING_SCALES]).astype('float32')


_uv = with_rings(UV)
_lo = _uv.min(0)
TEX_W, TEX_H = np.ceil((_uv.max(0) - _lo) * PX_PER_UNIT).astype(int) + 1
UV_PX = ((_uv - _lo) * PX_PER_UNIT).astype('float32')   # mesh + ring positions in the texture
TRIS = Delaunay(UV_PX).simplices                  # fixed triangulation, made once on the flat face


def _signed_area(P):
    a, b, c = P[TRIS[:, 0]], P[TRIS[:, 1]], P[TRIS[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


_UV_AREA = _signed_area(UV_PX)
_RING_TRI = (TRIS >= len(UV)).any(1)              # triangles that use a ring point


def _affines(P):
    """Per triangle: 2x3 affine frame px -> texture px, and which triangles face the camera."""
    area = _signed_area(P)
    front = (np.sign(area) == np.sign(_UV_AREA)) & (np.abs(area) > 1e-3)  # flipped = far side turned away
    src = np.concatenate([P[TRIS], np.ones(TRIS.shape + (1,), 'float32')], -1)   # (n, 3, 3) rows [x y 1]
    dst = UV_PX[TRIS]                                                             # (n, 3, 2)
    A = np.zeros((len(TRIS), 2, 3), 'float32')
    A[front] = np.linalg.solve(src[front], dst[front]).transpose(0, 2, 1)
    return A, front


def new_texture():
    return np.zeros((TEX_H, TEX_W, 4), 'float32')


def load_texture(path):
    """RGBA PNG -> float32 (TEX_H, TEX_W, 4) in [0, 1] (resized if it was made at another size)."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = HERE / path
    t = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if t is None:
        raise FileNotFoundError(path)
    if t.ndim == 2:
        t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGRA)
    elif t.shape[2] == 3:
        t = cv2.cvtColor(t, cv2.COLOR_BGR2BGRA)
    t = cv2.cvtColor(t, cv2.COLOR_BGRA2RGBA).astype('float32') / 255
    if t.shape[:2] != (TEX_H, TEX_W):
        t = cv2.resize(t, (TEX_W, TEX_H), interpolation=cv2.INTER_AREA)
    return t


def save_texture(tex, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = np.uint8(np.clip(tex, 0, 1) * 255 + .5)
    cv2.imwrite(str(path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))


def frame_to_uv(pts, xy):
    """One frame point (x, y) -> texture pixel (u, v), or None off the painted area."""
    P = with_rings(pts)
    A, front = _affines(P)
    q = np.asarray(xy, 'float32')
    a, b, c = P[TRIS[:, 0]], P[TRIS[:, 1]], P[TRIS[:, 2]]
    def side(p0, p1):
        return (p1[:, 0] - p0[:, 0]) * (q[1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (q[0] - p0[:, 0])
    s1, s2, s3 = side(a, b), side(b, c), side(c, a)
    inside = front & (((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0)))
    if not inside.any():
        return None
    return A[np.flatnonzero(inside)[0]] @ np.r_[q, 1]


def texture_scale(pts):
    """Texture pixels per frame pixel at this face size."""
    return PX_PER_UNIT / max(fm.face_scale(pts), 1e-6)


def render(tex, pts, shape):
    """Warp the texture onto the face. -> (RGB, alpha, (row slice, column slice)), covering only that box.

    The fixed triangles are rasterised into a triangle-id map (every GRID_STEP px), each pixel is
    mapped to the texture by its triangle's affine transform, and the texture is sampled with
    cv2.remap. Triangles turned away from the camera are skipped. Returns None if off-screen.
    """
    h, w = shape[:2]
    P = with_rings(pts)
    x0, y0 = np.floor(np.maximum(P.min(0) - 2, 0)).astype(int)
    x1, y1 = np.ceil(np.minimum(P.max(0) + 2, [w, h])).astype(int)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    A, front = _affines(P)
    gw, gh = (x1 - x0) // GRID_STEP + 2, (y1 - y0) // GRID_STEP + 2
    ids = np.full((gh, gw), -1, np.int32)
    G = np.round((P - [x0, y0]) / GRID_STEP * 16).astype(np.int32)            # grid coords, 4-bit subpixel
    for t in np.flatnonzero(front & _RING_TRI).tolist() + np.flatnonzero(front & ~_RING_TRI).tolist():
        # ring triangles first, so the face's own triangles win where a turned face overlaps them
        cv2.fillPoly(ids, [G[TRIS[t]]], int(t), cv2.LINE_8, shift=4)
    gy, gx = np.mgrid[:gh, :gw].astype('float32')
    X, Y = gx * GRID_STEP + np.float32(x0), gy * GRID_STEP + np.float32(y0)
    At = A[np.maximum(ids, 0)]                                                # (gh, gw, 2, 3)
    mu = At[..., 0, 0] * X + At[..., 0, 1] * Y + At[..., 0, 2]
    mv = At[..., 1, 0] * X + At[..., 1, 1] * Y + At[..., 1, 2]
    mu, mv = mu.astype('float32'), mv.astype('float32')
    mu[ids < 0] = -10
    mv[ids < 0] = -10
    SX, SY = np.meshgrid(np.arange(x1 - x0, dtype='float32') / GRID_STEP,
                         np.arange(y1 - y0, dtype='float32') / GRID_STEP)
    mu = cv2.remap(mu, SX, SY, cv2.INTER_LINEAR)
    mv = cv2.remap(mv, SX, SY, cv2.INTER_LINEAR)
    # straight colour would bleed dark fringes when interpolated, so warp premultiplied
    pre = np.concatenate([tex[..., :3] * tex[..., 3:], tex[..., 3:]], -1)
    out = cv2.remap(pre, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = out[..., 3]
    rgb = np.where(a[..., None] > 1e-4, out[..., :3] / np.maximum(a[..., None], 1e-4), 0)
    return np.clip(rgb, 0, 1).astype('float32'), np.clip(a, 0, 1), (slice(y0, y1), slice(x0, x1))


def stroke(tex, uv0, uv1, radius, color, erase=False, hardness=.6):
    """Paint (or erase) a soft round brush from uv0 to uv1 (texture pixels) into tex, in place."""
    r = max(radius, 1.)
    x0, y0 = np.floor(np.minimum(uv0, uv1) - r - 2).astype(int)
    x1, y1 = np.ceil(np.maximum(uv0, uv1) + r + 2).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, TEX_W), min(y1, TEX_H)
    if x1 <= x0 or y1 <= y0:
        return
    Y, X = np.mgrid[y0:y1, x0:x1].astype('float32')
    p, d = np.asarray(uv0, 'float32'), np.asarray(uv1, 'float32') - np.asarray(uv0, 'float32')
    t = np.clip(((X - p[0]) * d[0] + (Y - p[1]) * d[1]) / max(float(d @ d), 1e-6), 0, 1)
    dist = np.hypot(X - (p[0] + t * d[0]), Y - (p[1] + t * d[1])) / r       # 0 on the line, 1 at the edge
    inner = min(hardness, .99)
    brush = np.clip((1 - dist) / (1 - inner), 0, 1)
    brush = brush * brush * (3 - 2 * brush)                                  # smooth edge
    patch = tex[y0:y1, x0:x1]
    if erase:
        patch[..., 3] *= 1 - brush
        return
    c = np.asarray(color, 'float32')
    a_old = patch[..., 3:]
    a_new = brush[..., None]
    a = a_new + a_old * (1 - a_new)                                          # paint over, like Normal
    patch[..., :3] = np.where(a > 0, (c * a_new + patch[..., :3] * a_old * (1 - a_new)) / np.maximum(a, 1e-6),
                              patch[..., :3])
    patch[..., 3:] = a


def fill(tex, poly, color, alpha=1.):
    """Fill a polygon (texture pixels) with a colour, painted over what's there, in place."""
    m = np.zeros(tex.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly) * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    a_new = (m.astype('float32') / 255 * alpha)[..., None]
    a_old = tex[..., 3:]
    a = a_new + a_old * (1 - a_new)
    tex[..., :3] = np.where(a > 0, (np.asarray(color, 'float32') * a_new + tex[..., :3] * a_old * (1 - a_new))
                            / np.maximum(a, 1e-6), tex[..., :3])
    tex[..., 3:] = a


def uv(face_xy):
    """Face units on the flat face (origin between the eyes, y down, eye distance 1) -> texture pixels."""
    return (np.asarray(face_xy, 'float32') - _lo) * PX_PER_UNIT
