"""Face mesh lenses: track the 478-point MediaPipe face mesh and warp it.

A lens moves mesh vertices. Moves are stored in *face coordinates* so they
follow the face: origin between the eyes, x along the eye line (towards the
subject's left eye), y towards the chin, unit = distance between the eyes.
That frame includes reflection, so a lens behaves the same mirrored or not.

A lens has two parts, added together:
  ops      parametric edits evaluated on each frame's face (presets use these)
  offsets  per-vertex moves, (478, 2) face units (what dragging edits)

The image is warped piecewise-affinely over a Delaunay triangulation of the
moved mesh plus a fixed ring of points around the face, so the background
stays put (same method as CS180's face morphing, inverse-mapped per pixel).
"""
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import Delaunay

HERE = Path(__file__).parent
MODEL = HERE / 'models' / 'face_landmarker.task'
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
             'face_landmarker/float16/latest/face_landmarker.task')
LENS_DIR = HERE / 'lenses'
LENS_FORMAT = 'facelens-1'
N_POINTS = 478
DETECT_EDGE = 640           # frames are detected at this long edge
RING_SCALES = (1.6, 2.2)    # fixed anchor rings, relative to the face oval
GRID_STEP = 4               # warp map is computed every GRID_STEP px, then upsampled


class _Edge(tuple):
    start = property(lambda e: e[0])
    end = property(lambda e: e[1])


# MediaPipe's mesh connection sets, saved to mesh_topology.json so everything except FaceTracker
# works without mediapipe installed (the server renders filters without it).
_TOPOLOGY = json.loads((Path(__file__).parent / 'mesh_topology.json').read_text())


def _connections(name):
    return [_Edge(e) for e in _TOPOLOGY[name]]


def _group(name):
    return np.array(sorted({i for e in _connections(name) for i in (e.start, e.end)}))


TESSELATION = np.array([(e.start, e.end) for e in _connections('FACE_LANDMARKS_TESSELATION')])
CONTOURS = np.array([(e.start, e.end) for e in _connections('FACE_LANDMARKS_CONTOURS')])
GROUPS = {
    'right_eye': np.r_[_group('FACE_LANDMARKS_RIGHT_EYE'), _group('FACE_LANDMARKS_RIGHT_IRIS')],
    'left_eye': np.r_[_group('FACE_LANDMARKS_LEFT_EYE'), _group('FACE_LANDMARKS_LEFT_IRIS')],
    'lips': _group('FACE_LANDMARKS_LIPS'),
    'nose': _group('FACE_LANDMARKS_NOSE'),
    'oval': _group('FACE_LANDMARKS_FACE_OVAL'),
}
CHIN, FOREHEAD, NOSE_TIP = 152, 10, 1
MOUTH_CORNERS = [61, 291]


# --------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------

def ensure_model():
    if not MODEL.exists():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        print(f'downloading face landmark model -> {MODEL}')
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    return MODEL


class FaceTracker:
    """MediaPipe FaceLandmarker in video mode, with light temporal smoothing."""

    def __init__(self, smooth=.5, video=True):
        from mediapipe import Image, ImageFormat
        from mediapipe.tasks.python import BaseOptions, vision
        self._Image, self._fmt = Image, ImageFormat.SRGB
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ensure_model())),
                                            running_mode=mode, num_faces=1)
        self.det = vision.FaceLandmarker.create_from_options(opts)
        self.video, self.smooth = video, smooth
        self.prev = None
        self.t0 = time.monotonic()
        self.last_ts = -1

    def __call__(self, bgr):
        """BGR uint8 frame -> (478, 2) landmark pixel coordinates, or None."""
        h, w = bgr.shape[:2]
        s = min(1., DETECT_EDGE / max(h, w))
        small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
        img = self._Image(image_format=self._fmt, data=np.ascontiguousarray(small[..., ::-1]))
        if self.video:
            ts = max(int((time.monotonic() - self.t0) * 1000), self.last_ts + 1)
            self.last_ts = ts
            res = self.det.detect_for_video(img, ts)
        else:
            res = self.det.detect(img)
        if not res.face_landmarks:
            self.prev = None
            return None
        pts = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype='float32')
        if self.prev is not None and self.smooth > 0:
            # smooth more when the face is still (jitter), less when it moves fast
            move = np.median(np.linalg.norm(pts - self.prev, axis=1)) / max(face_scale(pts), 1)
            a = self.smooth * float(np.clip(1 - move * 20, 0, 1))
            pts = a * self.prev + (1 - a) * pts
        self.prev = pts
        return pts

    def close(self):
        self.det.close()


# --------------------------------------------------------------------------
# Face coordinates
# --------------------------------------------------------------------------

def face_scale(pts):
    return float(np.linalg.norm(pts[GROUPS['left_eye']].mean(0) - pts[GROUPS['right_eye']].mean(0)))


def face_frame(pts):
    """-> (origin, B): pixel = origin + face @ B.T, with B's columns the face
    x axis (eye line) and y axis (towards the chin), each one eye-distance long."""
    r, l = pts[GROUPS['right_eye']].mean(0), pts[GROUPS['left_eye']].mean(0)
    origin = (r + l) / 2
    ex = l - r
    ey = np.array([-ex[1], ex[0]])
    if np.dot(ey, pts[CHIN] - origin) < 0:
        ey = -ey
    return origin, np.stack([ex, ey], 1).astype('float32')


def to_face(pts, frame):
    origin, B = frame
    return (pts - origin) @ np.linalg.inv(B).T


def to_pixels(face_pts, frame):
    origin, B = frame
    return origin + face_pts @ B.T


# --------------------------------------------------------------------------
# Lenses
# --------------------------------------------------------------------------

def _center(f, at):
    if isinstance(at, str):
        return f[GROUPS[at]].mean(0)
    return f[np.atleast_1d(at)].mean(0)


def eval_ops(f, ops):
    """Parametric edits on face-coordinate landmarks f -> (N, 2) offsets."""
    off = np.zeros_like(f)
    for op in ops:
        kind = op['type']
        if kind == 'bulge':        # scale around a point: amount > 0 grows, < 0 shrinks
            for at in np.atleast_1d(op['at']) if not isinstance(op['at'], str) else [op['at']]:
                c = _center(f, at)
                d = f - c
                w = np.exp(-(d ** 2).sum(1) / (2 * op['radius'] ** 2))
                off += op['amount'] * w[:, None] * d
        elif kind == 'move':       # push landmarks (with falloff) by a face-space vector
            for i in op['at']:
                d = f - f[i]
                w = np.exp(-(d ** 2).sum(1) / (2 * op['radius'] ** 2))
                off += w[:, None] * np.asarray(op['by'], dtype='float32')
        elif kind == 'squeeze':    # pull the lower face towards the midline (slim jaw / chin)
            y0, y1 = f[NOSE_TIP, 1], f[CHIN, 1]
            t = np.clip((f[:, 1] - y0) / max(y1 - y0, 1e-6), 0, 1)
            t = t * t * (3 - 2 * t)
            off[:, 0] -= op['amount'] * f[:, 0] * t
        elif kind == 'stretch':    # scale the whole face: [sx, sy] - 1
            off += f * (np.asarray(op['by'], dtype='float32'))
        elif kind == 'swirl':      # twist around a point: amount = turn (radians) at the centre, fading with distance
            for at in np.atleast_1d(op['at']) if not isinstance(op['at'], str) else [op['at']]:
                c = _center(f, at)
                d = f - c
                a = op['amount'] * np.exp(-(d ** 2).sum(1) / (2 * op['radius'] ** 2))
                cos, sin = np.cos(a), np.sin(a)
                off[:, 0] += cos * d[:, 0] - sin * d[:, 1] - d[:, 0]
                off[:, 1] += sin * d[:, 0] + cos * d[:, 1] - d[:, 1]
        else:
            raise ValueError(f'unknown lens op {kind!r}')
    return off.astype('float32')


PRESETS = {
    'none': [],
    'big_eyes': [dict(type='bulge', at=['left_eye', 'right_eye'], radius=.25, amount=.9)],
    'slim': [dict(type='squeeze', amount=.32)],
    'smile': [dict(type='move', at=MOUTH_CORNERS, by=[0, -.14], radius=.14),
              dict(type='bulge', at='lips', radius=.3, amount=.2)],
    'tiny_mouth': [dict(type='bulge', at='lips', radius=.3, amount=-.55)],
    'alien': [dict(type='bulge', at=['left_eye', 'right_eye'], radius=.25, amount=.8),
              dict(type='squeeze', amount=.35),
              dict(type='bulge', at='lips', radius=.25, amount=-.4),
              dict(type='stretch', by=[0, .1])],
    'long_face': [dict(type='stretch', by=[-.08, .2])],
    # From the Face warp lab notebook: a bubble nose, a face pinched towards the nose, a portrait twisted around it.
    'bubble_nose': [dict(type='bulge', at='nose', radius=.3, amount=1.1)],
    'pinched': [dict(type='bulge', at='nose', radius=.8, amount=-.45)],
    'twisted': [dict(type='swirl', at='nose', radius=.55, amount=1.4)],
}


def new_lens(name, ops=None):
    return dict(format=LENS_FORMAT, name=name, ops=list(ops or []),
                offsets=np.zeros((N_POINTS, 2), dtype='float32'))


def load_lens(path):
    d = json.loads(Path(path).read_text())
    if d.get('format') != LENS_FORMAT:
        raise ValueError(f'{path} is not a face lens')
    lens = new_lens(d.get('name', Path(path).stem), d.get('ops'))
    if d.get('offsets'):
        lens['offsets'][:] = np.asarray(d['offsets'], dtype='float32')
    lens['path'] = str(path)
    return lens


def save_lens(lens, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    off = lens['offsets']
    d = dict(format=LENS_FORMAT, name=lens['name'], ops=lens['ops'],
             offsets=np.round(off, 5).tolist() if np.abs(off).max() > 0 else None)
    path.write_text(json.dumps(d))
    lens['path'] = str(path)


def write_presets(folder=LENS_DIR):
    for name, ops in PRESETS.items():
        p = Path(folder) / f'{name}.json'
        if not p.exists():
            save_lens(new_lens(name, ops), p)


def lens_offsets(f, lens):
    """Total face-coordinate offsets of a lens on face-coordinate landmarks f."""
    return eval_ops(f, lens['ops']) + lens['offsets']


def apply_lens(pts, lens):
    """Landmark pixels -> moved landmark pixels."""
    frame = face_frame(pts)
    f = to_face(pts, frame)
    return to_pixels(f + lens_offsets(f, lens), frame)


# --------------------------------------------------------------------------
# Warp
# --------------------------------------------------------------------------

def anchor_ring(pts):
    oval = pts[GROUPS['oval']]
    c = oval.mean(0)
    return np.concatenate([c + s * (oval - c) for s in RING_SCALES]).astype('float32')


def warp(img, src, dst):
    """Warp img so landmarks at src move to dst. Pixels outside the anchor
    ring are unchanged. Returns a new image."""
    if np.abs(dst - src).max() < .25:
        return img
    ring = anchor_ring(src)
    P_src = np.concatenate([src, ring])
    P_dst = np.concatenate([dst, ring])
    h, w = img.shape[:2]
    x0, y0 = np.floor(np.maximum(ring.min(0), 0)).astype(int)
    x1, y1 = np.ceil(np.minimum(ring.max(0), [w - 1, h - 1])).astype(int) + 1
    if x1 - x0 < 4 or y1 - y0 < 4:
        return img
    tri = Delaunay(P_dst)
    gx = np.arange(x0, x1 + GRID_STEP, GRID_STEP, dtype='float32')
    gy = np.arange(y0, y1 + GRID_STEP, GRID_STEP, dtype='float32')
    X, Y = np.meshgrid(gx, gy)
    q = np.stack([X.ravel(), Y.ravel()], 1)
    s = tri.find_simplex(q)
    inside = s >= 0
    T = tri.transform[s[inside]]                          # (n, 3, 2) barycentric transforms
    b = np.einsum('nij,nj->ni', T[:, :2], q[inside] - T[:, 2])
    bary = np.c_[b, 1 - b.sum(1)]
    m = q.copy()
    m[inside] = np.einsum('ni,nij->nj', bary, P_src[tri.simplices[s[inside]]])
    mx = m[:, 0].reshape(X.shape)
    my = m[:, 1].reshape(X.shape)
    # upsample: pixel x0+i sits at grid coordinate i/step
    SX, SY = np.meshgrid(np.arange(x1 - x0, dtype='float32') / GRID_STEP,
                         np.arange(y1 - y0, dtype='float32') / GRID_STEP)
    mx = cv2.remap(mx.astype('float32'), SX, SY, cv2.INTER_LINEAR)
    my = cv2.remap(my.astype('float32'), SX, SY, cv2.INTER_LINEAR)
    out = img.copy()
    out[y0:y1, x0:x1] = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------

def draw_mesh(img, pts, color=(255, 255, 255), alpha=.35, contours=True):
    overlay = img.copy()
    p = np.round(pts * 16).astype(np.int32)
    lines = [np.stack([p[a], p[b]]) for a, b in TESSELATION]
    cv2.polylines(overlay, lines, False, color, 1, cv2.LINE_AA, shift=4)
    out = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    if contours:
        lines = [np.stack([p[a], p[b]]) for a, b in CONTOURS]
        cv2.polylines(out, lines, False, (80, 220, 255), 1, cv2.LINE_AA, shift=4)
    return out
