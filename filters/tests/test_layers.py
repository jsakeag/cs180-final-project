"""Tests for layers.py. Run from filters/:  python3 -m pytest tests

The blend values and golden images come from mock-photoshop's test suite
(tests/test_blend.cpp, tests/golden/blend_*.png), so this checks the numpy port
against the C++ original.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import layers as L  # noqa: E402

MODES = ['multiply', 'screen', 'overlay', 'soft_light', 'hard_light',
         'darken', 'lighten', 'difference', 'color_dodge', 'color_burn']


def to_bytes(p):
    """Premultiplied float RGBA -> 8-bit straight RGBA, rounded as blend.cpp does (half away from zero)."""
    rgb, a = L.unpremultiply(p)
    out = np.floor(np.clip(np.concatenate([rgb, a[..., None]], -1), 0, 1) * 255 + .5).astype(np.uint8)
    out[a <= 0] = 0
    return out


def from_bytes(c):
    c = np.asarray(c, dtype='float64') / 255
    return L.premultiply(c[..., :3], c[..., 3])


def mix(mode, dst, src):
    return tuple(int(v) for v in to_bytes(L.blend(mode, from_bytes(dst), from_bytes(src))))


def grey(mode, b, s):
    r = mix(mode, (b, b, b, 255), (s, s, s, 255))
    assert r[3] == 255 and r[0] == r[1] == r[2]
    return r[0]


@pytest.mark.parametrize('mode, b, s, want', [
    ('multiply', 102, 204, 82), ('screen', 102, 204, 224),
    ('overlay', 102, 204, 163), ('overlay', 204, 102, 194),
    ('hard_light', 102, 204, 194), ('hard_light', 204, 102, 163),
    ('soft_light', 102, 204, 138), ('soft_light', 204, 102, 196),
    ('soft_light', 64, 255, 128), ('soft_light', 128, 0, 64),
    ('darken', 102, 204, 102), ('lighten', 102, 204, 204), ('difference', 77, 77, 0),
    ('color_dodge', 51, 102, 85), ('color_dodge', 102, 204, 255),
    ('color_dodge', 0, 255, 0), ('color_dodge', 1, 255, 255),
    ('color_burn', 102, 204, 64), ('color_burn', 204, 153, 170), ('color_burn', 51, 102, 0),
    ('color_burn', 255, 0, 255), ('color_burn', 254, 0, 0),
])
def test_blend_values(mode, b, s, want):
    assert grey(mode, b, s) == want


def test_normal():
    red, blue = (255, 0, 0, 255), (0, 0, 255, 255)
    assert mix('normal', blue, red) == red
    assert mix('normal', blue, (0, 0, 0, 0)) == blue
    assert mix('normal', (255, 0, 0, 128), (0, 0, 255, 128)) == (85, 0, 170, 192)


def test_coverage_rules():
    for m in MODES:
        assert mix(m, (0, 0, 0, 0), (200, 100, 50, 128)) == (200, 100, 50, 128)
        assert mix(m, (10, 200, 30, 90), (0, 0, 0, 0)) == (10, 200, 30, 90)
        assert mix(m, (255, 255, 255, 128), (0, 0, 0, 128))[3] == 192
    assert mix('multiply', (255, 255, 255, 255), (0, 0, 0, 128)) == (127, 127, 127, 255)
    assert mix('difference', (255, 255, 255, 128), (255, 0, 0, 255)) == (127, 128, 128, 255)


def golden_inputs(size=128):
    """The backdrop and source from test_blend.cpp's golden test, as 8-bit RGBA."""
    y, x = np.mgrid[:size, :size]
    bx = np.minimum(x, 111) * 255 // 111
    sy = y * 255 // (size - 1)
    back = np.where((y < 64)[..., None], np.stack([bx, bx, bx, 0 * bx + 255], -1),
                    np.stack([bx, 255 - bx, 0 * bx + 128, 0 * bx + 255], -1))
    back[x >= 112] = 0
    alpha = np.where(y < 96, 255, 128)
    src = np.where((x < 56)[..., None], np.stack([sy, sy, sy, alpha], -1),
                   np.stack([255 - sy, sy, 0 * sy + 64, alpha], -1))
    return back, src


@pytest.mark.parametrize('mode', MODES)
def test_golden(mode):
    back, src = golden_inputs()
    got = to_bytes(L.blend(mode, from_bytes(back), from_bytes(src))).astype(int)
    want = np.asarray(Image.open(HERE / 'golden' / f'blend_{mode}.png').convert('RGBA')).astype(int)
    assert np.abs(got - want).max() <= 1, f'{mode}: max diff {np.abs(got - want).max()}'


def test_neutral_layers_leave_image_alone():
    rng = np.random.default_rng(0)
    img = rng.random((40, 60, 3), dtype='float32')
    stack = {'layers': [
        {'type': 'solid', 'blend': 'overlay', 'color': [128, 128, 128]},      # 0.5 grey: overlay's neutral
        {'type': 'solid', 'blend': 'multiply', 'color': '#ffffff'},
        {'type': 'solid', 'blend': 'screen', 'color': '#000000'},
        {'type': 'grain', 'blend': 'overlay', 'amount': 0.0},
        {'type': 'vignette', 'blend': 'multiply', 'amount': 0.0},
        {'type': 'glow', 'blend': 'screen', 'opacity': 0.0},
    ]}
    out = L.Stack(stack)(img)
    assert np.abs(out - img).max() < 3e-3          # 128/255 is a hair off 0.5


def test_vignette_darkens_corners_not_centre():
    img = np.full((90, 160, 3), .8, 'float32')
    out = L.Stack({'layers': [{'type': 'vignette', 'blend': 'multiply', 'amount': .6}]})(img)
    assert abs(out[45, 80, 0] - .8) < 1e-3 and out[0, 0, 0] < .5


@pytest.mark.parametrize('path', sorted((HERE.parent / 'stacks').glob('*.json')), ids=lambda p: p.stem)
def test_starter_stacks(path):
    stack = L.Stack(L.load_stack(path))
    if stack.needs_face:
        pytest.skip('needs a face: see test_facemask.py / test_facepaint.py')
    img = np.random.default_rng(1).random((72, 128, 3), dtype='float32')
    out = stack(img)
    assert out.shape == img.shape and out.dtype == np.float32
    assert 0 <= out.min() and out.max() <= 1 and np.abs(out - img).mean() > .01
    frame = (img * 255).astype(np.uint8)
    assert stack.bgr(frame).shape == frame.shape


def test_save_load_roundtrip(tmp_path):
    s = {'name': 'x', 'layers': [{'type': 'solid', 'blend': 'Soft Light', 'color': '#123456'}]}
    L.save_stack(s, tmp_path / 'x.json')
    back = L.load_stack(tmp_path / 'x.json')
    assert back['layers'][0]['blend'] == 'soft_light'
    assert json.loads((tmp_path / 'x.json').read_text())['format'] == L.STACK_FORMAT


def test_bad_stack_rejected():
    with pytest.raises(ValueError):
        L.check_stack({'layers': [{'type': 'sparkles'}]})
    with pytest.raises(ValueError):
        L.check_stack({'layers': [{'type': 'solid', 'blend': 'dissolve'}]})


@pytest.mark.parametrize('mode', ['normal'] + MODES)
def test_opaque_fast_path_matches_blend(mode):
    rng = np.random.default_rng(2)
    base, colour = rng.random((2, 30, 40, 3), dtype='float32')
    cover = rng.random((30, 40), dtype='float32')
    slow = L.blend(mode, L.premultiply(base, np.ones((30, 40), 'float32')), L.premultiply(colour, cover))
    assert np.allclose(slow[..., 3], 1)
    assert np.abs(L.blend_opaque(mode, base, colour, cover) - slow[..., :3]).max() < 1e-5
    assert np.abs(L.blend_opaque(mode, base, colour, .4)
                  - L.blend_opaque(mode, base, colour, np.full((30, 40), .4, 'float32'))).max() < 1e-6


@pytest.mark.parametrize('mode', ['normal'] + MODES)
def test_solid_curve_path_matches_direct(mode):
    base = np.random.default_rng(3).random((30, 40, 3), dtype='float32')
    colour = np.array([.9, .4, .1], 'float32')
    direct = L.blend_opaque(mode, base, np.broadcast_to(colour, base.shape), .7)
    via = L.apply_curves(base, L.blend_curves(mode, colour, .7))
    tol = .02 if mode in ('soft_light', 'color_dodge', 'color_burn') else 1e-3   # steep near 0 / 1
    assert np.abs(via - direct).max() < tol
    assert np.abs(via - direct).mean() < 1e-3
