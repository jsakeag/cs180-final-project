"""Tests for facepaint.py and paint layers. Run from filters/:  python3 -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import facepaint as P  # noqa: E402
import layers as L  # noqa: E402

SHAPE = (768, 512)
PTS = np.load(HERE / 'fixtures' / 'kodim04_face.npy')


def test_landmarks_map_to_their_texture_positions():
    for i in [1, 10, 33, 152, 263]:
        uv = P.frame_to_uv(PTS, PTS[i])
        assert uv is not None and np.abs(uv - P.UV_PX[i]).max() < 1.5


def test_paint_lands_where_it_was_painted():
    q = PTS[1] + [6, 20]                                   # below the nose tip
    tex = P.new_texture()
    uv = P.frame_to_uv(PTS, q)
    P.stroke(tex, uv, uv, 10, (1, 0, 0))
    rgb, a, (ys, xs) = P.render(tex, PTS, SHAPE)
    full = np.zeros(SHAPE, 'float32')
    full[ys, xs] = a
    x, y = np.round(q).astype(int)
    assert full[y, x] > .9 and np.allclose(rgb[y - ys.start, x - xs.start], [1, 0, 0], atol=.02)
    assert full[:200].max() == 0                           # nothing far above the face
    assert (full > .5).sum() < 800                         # a small dot, not a smear


def test_empty_texture_is_transparent():
    _, a, _ = P.render(P.new_texture(), PTS, SHAPE)
    assert a.max() == 0


def test_rings_carry_paint_past_the_face():
    tex = P.new_texture()
    tex[..., 3] = 1
    _, a, (ys, xs) = P.render(tex, PTS, SHAPE)
    oval = PTS[[10]]                                       # forehead top
    above = np.round(oval[0] - [0, .4 * np.linalg.norm(PTS[33] - PTS[263])]).astype(int)
    assert a[above[1] - ys.start, above[0] - xs.start] > .9


def test_off_screen_face():
    assert P.render(P.new_texture(), PTS + 5000, SHAPE) is None


def test_texture_roundtrip(tmp_path):
    tex = P.new_texture()
    P.fill(tex, [[10, 10], [200, 10], [100, 150]], (.2, .4, .6))
    P.save_texture(tex, tmp_path / 't.png')
    back = P.load_texture(tmp_path / 't.png')
    assert back.shape == tex.shape and np.abs(back - tex).max() <= 1 / 255 + 1e-6


def test_eraser():
    tex = P.new_texture()
    P.stroke(tex, (300, 300), (400, 300), 20, (0, 1, 0))
    P.stroke(tex, (300, 300), (400, 300), 30, (0, 0, 0), erase=True)
    assert tex[..., 3].max() < 1e-3


def test_paint_layer_validation():
    with pytest.raises(ValueError, match='path'):
        L.check_stack({'layers': [{'type': 'paint'}]})
    with pytest.raises(ValueError, match='mask'):
        L.check_stack({'layers': [{'type': 'paint', 'path': 'x.png', 'mask': 'lips'}]})


def test_cat_stack():
    stack = L.Stack(L.load_stack(HERE.parent / 'stacks' / 'cat.json'))
    assert stack.needs_face
    img = np.full(SHAPE + (3,), .7, 'float32')
    assert np.array_equal(stack(img), img)                 # no face: nothing drawn
    out = stack(img, PTS)
    nose = np.round(PTS[1]).astype(int)
    assert out[nose[1] + 3, nose[0]].max() < .3            # black cat nose on the nose tip
