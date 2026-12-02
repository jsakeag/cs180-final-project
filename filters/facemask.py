"""Face region masks from the 478-point face mesh, for masking effect layers.

    m, (ys, xs) = face_mask(img.shape, pts, {'face': ['lips'], 'feather': .05})

A mask spec is a region name ('lips') or a dict:

    face     region name or list of names (unioned), see REGIONS
    feather  soft edge, Gaussian sigma in face units (eye distance = 1); default .04
    grow     grow (> 0) or shrink (< 0) the region, face units; default 0
    invert   true: everything except the region

Sizes are in face units, so a mask fits the same whether the face is near or
far. Masks follow the landmarks they're given: in camera.py those are the
lens-moved points, so a lips mask stays on the lips of an alien lens too.
"""
from collections import defaultdict

import cv2
import numpy as np

import facemesh as fm
from layers import _blur

DEFAULT_FEATHER = .04
SUB = 16                    # fillPoly subpixel precision (shift=4)


def _chains(name):
    """Ordered vertex lists of a MediaPipe connection set: closed loops or open arcs."""
    adj = defaultdict(set)
    for e in fm._connections(name):
        adj[e.start].add(e.end)
        adj[e.end].add(e.start)
    seen, out = set(), []
    for s in [k for k in adj if len(adj[k]) == 1] + list(adj):   # arcs from an end, then loops
        if s in seen:
            continue
        path, cur = [s], s
        seen.add(s)
        while nxt := [n for n in adj[cur] if n not in seen]:
            cur = nxt[0]
            path.append(cur)
            seen.add(cur)
        out.append(np.array(path))
    return out


def _brow(name):
    """Upper and lower brow arcs: (a, b), joined into one outline by _polygon()."""
    return tuple(_chains(name))


_lips = _chains('FACE_LANDMARKS_LIPS')
_outer = next(c for c in _lips if fm.MOUTH_CORNERS[0] in c)
_inner = next(c for c in _lips if fm.MOUTH_CORNERS[0] not in c)
OUTLINES = {
    'face': _chains('FACE_LANDMARKS_FACE_OVAL')[0],
    'lips_outer': _outer,
    'mouth': _inner,
    'left_eye': _chains('FACE_LANDMARKS_LEFT_EYE')[0],
    'right_eye': _chains('FACE_LANDMARKS_RIGHT_EYE')[0],
    'left_brow': _brow('FACE_LANDMARKS_LEFT_EYEBROW'),
    'right_brow': _brow('FACE_LANDMARKS_RIGHT_EYEBROW'),
    'nose': fm.GROUPS['nose'],                          # drawn as its convex hull
}
IRISES = {'left_iris': 473, 'right_iris': 468}          # centre landmark; the next 4 ring it
IRIS_PTS = {473: [474, 475, 476, 477], 468: [469, 470, 471, 472]}

# region -> (outlines added, outlines cut out). 'left' / 'right' are the subject's own.
REGIONS = {
    'face': (['face'], []),
    'skin': (['face'], ['left_eye', 'right_eye', 'left_brow', 'right_brow', 'lips_outer']),
    'lips': (['lips_outer'], ['mouth']),
    'mouth': (['mouth'], []),
    'eyes': (['left_eye', 'right_eye'], []),
    'left_eye': (['left_eye'], []),
    'right_eye': (['right_eye'], []),
    'irises': (['left_iris', 'right_iris'], []),
    'brows': (['left_brow', 'right_brow'], []),
    'nose': (['nose'], []),
    'background': (['face'], []),                        # = face, inverted
}


def parse(spec):
    """A region name or a dict -> normalised dict (raises ValueError on unknown regions)."""
    if isinstance(spec, str):
        spec = {'face': spec}
    spec = dict(spec)
    names = spec.get('face', [])
    names = [names] if isinstance(names, str) else list(names)
    if not names:
        raise ValueError('mask needs "face": a region name or a list of them')
    for n in names:
        if n not in REGIONS:
            raise ValueError(f'unknown face region {n!r}; have: {", ".join(REGIONS)}')
    invert = bool(spec.get('invert', False))
    if names == ['background']:              # 'background' = the face, inverted. Rewritten so parse() is
        names, invert = ['face'], not invert  # idempotent: Stack parses once and face_mask() again.
    return {'face': names, 'feather': float(spec.get('feather', DEFAULT_FEATHER)),
            'grow': float(spec.get('grow', 0.)), 'invert': invert}


def _polygon(pts, outline):
    idx = OUTLINES[outline]
    if isinstance(idx, tuple):                          # brow: join the arcs end to end
        a, b = idx
        if np.linalg.norm(pts[a[-1]] - pts[b[0]]) > np.linalg.norm(pts[a[-1]] - pts[b[-1]]):
            b = b[::-1]
        idx = np.r_[a, b]
    return pts[idx]


def _draw(mask, pts, outline, value, offset):
    if outline in IRISES:
        c = IRISES[outline]
        r = float(np.linalg.norm(pts[IRIS_PTS[c]] - pts[c], axis=1).mean())
        centre = np.round((pts[c] - offset) * SUB).astype(int)
        cv2.circle(mask, tuple(int(v) for v in centre), round(r * SUB), value, -1, cv2.LINE_AA, shift=4)
        return
    p = _polygon(pts, outline) - offset
    if outline == 'nose':
        p = cv2.convexHull(p.astype('float32'))[:, 0]
    cv2.fillPoly(mask, [np.round(p * SUB).astype(np.int32)], value, cv2.LINE_AA, shift=4)


def _outline_pts(pts, outline):
    if outline in IRISES:
        c = IRISES[outline]
        return pts[[c] + IRIS_PTS[c]]
    return _polygon(pts, outline)


def face_mask(shape, pts, spec):
    """-> (float32 mask in [0, 1], (row slice, column slice)): the mask covers only that box of the image.

    shape: image shape; pts: (478, 2) landmark pixels in that image; spec: see parse().
    An inverted mask covers the whole image.
    """
    spec = parse(spec)
    h, w = shape[:2]
    scale = fm.face_scale(pts)
    grow_px = spec['grow'] * scale
    sigma = max(spec['feather'], 0.) * scale
    added = [o for n in spec['face'] for o in REGIONS[n][0]]
    cut = [o for n in spec['face'] for o in REGIONS[n][1]]
    cut = [o for o in cut if o not in added]            # 'lips' + 'mouth' together keep the mouth
    # box around the region, with room for growing and feathering
    corners = np.concatenate([_outline_pts(pts, o) for o in added])
    margin = max(grow_px, 0) + 3 * sigma + 2
    x0, y0 = np.floor(corners.min(0) - margin).astype(int)
    x1, y1 = np.ceil(corners.max(0) + margin).astype(int) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:                            # face entirely off-screen
        m, box = np.zeros((0, 0), 'float32'), (slice(0, 0), slice(0, 0))
    else:
        offset = np.array([x0, y0], 'float32')
        m8 = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for o in added:
            _draw(m8, pts, o, 255, offset)
        for o in cut:
            _draw(m8, pts, o, 0, offset)
        if abs(grow_px) >= 1:          # distance transform: same cost for any distance (dilate isn't)
            inside = m8 > 127
            if grow_px > 0:
                m8 = np.where(cv2.distanceTransform(np.uint8(~inside), cv2.DIST_L2, 5) <= grow_px, 255, 0)
            else:
                m8 = np.where(cv2.distanceTransform(np.uint8(inside), cv2.DIST_L2, 5) > -grow_px, 255, 0)
            m8 = m8.astype(np.uint8)
        m = m8.astype('float32') * np.float32(1 / 255)
        m = np.clip(_blur(m, sigma), 0, 1)            # resampling can overshoot by a hair
        box = (slice(y0, y1), slice(x0, x1))
    if spec['invert']:
        full = np.ones((h, w), 'float32')
        full[box] -= m
        return full, (slice(0, h), slice(0, w))
    return m, box
