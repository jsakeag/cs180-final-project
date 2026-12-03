"""Tests for photofilter.py's finishing step (split toning, fade, mix). Run from filters/:  python3 -m pytest tests"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bundle as B        # noqa: E402
import photofilter as pf  # noqa: E402

LOOK = HERE.parent / 'looks' / 'golden.json'


def photo(h=40, w=60):
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    return np.stack([xx, yy, .5 + .4 * np.sin(5 * xx * yy)], -1).astype('float32')


def fitted():
    f = pf.load_filter(LOOK)
    x = photo()
    return f, x, pf.fit(x, f)


def test_neutral_finish_changes_nothing():
    f, x, models = fitted()
    out = pf.grade_pixels(x, models, f['controls'], f['hsl'])
    assert pf.finish(x, out, f['controls']) is out
    assert np.array_equal(pf.render(x, models, f['controls'], f['hsl']),
                          pf.apply_detail(out, f['controls']))


def test_mix_blends_with_the_original():
    f, x, models = fitted()
    full = pf.render(x, models, {**f['controls'], 'mix': 1, 'fade': .1}, f['hsl'])
    none = pf.render(x, models, {**f['controls'], 'mix': 0, 'fade': .1}, f['hsl'])
    half = pf.render(x, models, {**f['controls'], 'mix': .5, 'fade': .1}, f['hsl'])
    assert np.allclose(none, x)
    assert np.allclose(half, (x + full) / 2, atol=1e-6)


def test_fade_lifts_blacks():
    out = pf.finish(np.zeros((1, 3), 'float32'), np.zeros((1, 3), 'float32'), {'fade': .5})
    assert np.allclose(out, .15)


def test_split_toning_shifts_hue_not_brightness():
    grey = np.full((2, 3), .2, 'float32')
    grey[1] = .8
    out = pf.finish(grey, grey, {'shadow_hue': 240, 'shadow_amt': 1, 'highlight_hue': 30, 'highlight_amt': 1})
    assert np.allclose(pf.light(out), pf.light(grey), atol=1e-6)    # brightness-neutral tints
    assert out[0, 2] > out[0, 0]                                     # shadows go blue
    assert out[1, 0] > out[1, 2]                                     # highlights go orange


def test_lut_includes_finish():
    f, x, models = fitted()
    c = {**f['controls'], 'fade': .4}
    lut = pf.bake_lut(models['global'], c, f['hsl'], size=5)
    assert lut.min() >= .4 * .3 - 1e-6


def test_bundle_accepts_new_controls_in_range():
    look = json.loads(LOOK.read_text())
    look['controls'].update(shadow_hue=190, shadow_amt=.3, highlight_hue=35, highlight_amt=.2, fade=.25, mix=.8)
    assert B.check_look(look)['controls']['fade'] == .25
    for key, bad in [('shadow_amt', 1.5), ('fade', -.1), ('mix', 2), ('highlight_hue', 400)]:
        with pytest.raises(B.BundleError):
            B.check_look({**look, 'controls': {**look['controls'], key: bad}})


def test_hsv_conversion_matches_matplotlib():
    """hsl_mixer uses numpy ports of matplotlib's rgb_to_hsv / hsv_to_rgb (the server has no matplotlib)."""
    mc = pytest.importorskip('matplotlib.colors')
    rng = np.random.default_rng(0)
    x = rng.random((20000, 3)).astype('float32')
    x[:200] = x[:200, :1]          # greys
    x[200:400, 2] = x[200:400, 0]  # ties between channels
    x[400:450] = 0
    hsv = mc.rgb_to_hsv(x)
    assert np.array_equal(pf.rgb_to_hsv(x), hsv)
    assert np.array_equal(pf.hsv_to_rgb(hsv), mc.hsv_to_rgb(hsv))
