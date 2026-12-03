"""Filter Studio renders like filters/photofilter.py, and the web app (engine.js) like the desktop app.

The JS checks run engine.js in Node (skipped if node isn't installed).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
import filter_studio as fs  # noqa: E402
import photofilter as pf    # noqa: E402

NODE = shutil.which('node')
needs_node = pytest.mark.skipif(NODE is None, reason='node not installed')


def tuned_look():
    """The golden look with every control and some HSL bands moved (values that map to whole slider steps)."""
    look = json.loads((ROOT / 'filters' / 'looks' / 'golden.json').read_text())
    look['controls'].update(strength=.7, tone=.9, color=.6, exposure=.3, temperature=.25, tint=.1,
                            contrast=.2, saturation=1.2, vibrance=.15, clarity=.2, texture=-.1,
                            zones=[.02, -.01, 0, .01, -.02], shadow_hue=190, shadow_amt=.3,
                            highlight_hue=35, highlight_amt=.25, fade=.2, mix=.9)
    look['hsl']['blue'] = [10, .2, -.05]
    look['hsl']['orange'] = [-5, -.1, .03]
    return look


def photo(h=48, w=64):
    """A smooth colourful test photo (plus a little noise) as uint8."""
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    img = np.stack([.5 + .45 * np.sin(6 * xx + 1), .5 + .4 * np.cos(5 * yy), .3 + .6 * xx * yy], -1)
    img += np.random.default_rng(3).normal(0, .03, img.shape)
    return (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)


def studio_params(**extra):
    look = tuned_look()
    settings, stats, _, extras = fs.recipe_from_project_look(look)
    settings.update(extra)
    return look, settings, stats, extras


def run_js(job):
    res = subprocess.run([NODE, str(HERE / 'parity.js')], input=json.dumps(job), capture_output=True,
                         text=True, check=True)
    return json.loads(res.stdout)


def model_json(model):
    return {'light': np.asarray(model['light']).tolist(), 'rgb': np.asarray(model['rgb']).tolist(),
            'zones': np.asarray(model['zones']).tolist()}


# ------------------------------------------------------------------ Python vs photofilter

def test_sliders_are_photofilter_controls():
    """A look loaded into Filter Studio renders exactly as photofilter renders it."""
    look, settings, stats, extras = studio_params()
    img = photo()
    x = img.astype(np.float32) / 255
    model = fs.Matcher().fit(x, stats)
    ref = pf.render(x, model, look['controls'], look['hsl'])
    ours = fs.render(img, settings, (model, extras)).astype(np.float32) / 255
    assert np.abs(np.clip(ref, 0, 1) - ours).max() <= .5 / 255 + 1e-6
    grid = np.random.default_rng(0).random((500, 3)).astype(np.float32)
    assert np.allclose(fs.grade(grid, settings, (model, extras)),
                       pf.render(grid, model, look['controls'], look['hsl'], spatial=False), atol=1e-6)


def test_controls_round_trip():
    _, settings, _, _ = studio_params()
    assert fs.from_controls(fs.to_controls(settings)) == {k: settings[k] for k in fs.from_controls({})}


# ------------------------------------------------------------------------ JS vs Python

@needs_node
def test_js_fit_matches_photofilter():
    _, _, stats, _ = studio_params()
    img = photo()
    rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], -1)
    js = run_js({'fit': True, 'rgba': rgba.ravel().tolist(), 'stats': stats})['fit']
    py = fs.Matcher().fit(img.astype(np.float32) / 255, stats)
    assert np.allclose(js['light'], py['light'], atol=1e-4)
    assert np.allclose(js['rgb'], py['rgb'], atol=1e-4)
    assert np.allclose(js['zones'], py['zones'], atol=1e-4)


@needs_node
def test_js_grade_matches_python():
    _, settings, stats, extras = studio_params(fade=20, shadow_amt=30, highlight_amt=25, strength=80)
    model = fs.Matcher().fit(photo().astype(np.float32) / 255, stats)
    grid = np.random.default_rng(1).random((2000, 3)).astype(np.float32)
    js = run_js({'grid': grid.tolist(), 'params': settings, 'model': model_json(model), 'extras': extras})
    assert np.abs(np.asarray(js['grid']) - fs.grade(grid, settings, (model, extras))).max() < 5e-4


@needs_node
def test_js_render_matches_python():
    """Whole photo, including clarity / fine detail and the vignette (grain is drawn differently)."""
    _, settings, stats, extras = studio_params(fade=10, shadow_amt=20, vignette=40)
    img = photo()
    model = fs.Matcher().fit(img.astype(np.float32) / 255, stats)
    rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], -1)
    js = run_js({'render': True, 'rgba': rgba.ravel().tolist(), 'w': img.shape[1], 'h': img.shape[0],
                 'params': settings, 'model': model_json(model), 'extras': extras})
    py = fs.render(img, settings, (model, extras)).astype(int)
    exact = np.asarray(js['exact']).reshape(rgba.shape)[..., :3]
    fast = np.asarray(js['fast']).reshape(rgba.shape)[..., :3]
    assert np.abs(exact - py).max() <= 1
    # The live preview uses a 49^3 table: off by a level or two where a curve bends sharply
    # (saved photos and LUTs use the exact path).
    d = np.abs(fast - py)
    assert np.percentile(d, 99) <= 2 and d.max() <= 6


@needs_node
def test_js_reads_looks_like_python():
    look = tuned_look()
    settings, stats, name, extras = fs.recipe_from_project_look(look)
    js = run_js({'look': look})['look']
    assert js['settings'] == settings and js['name'] == name and js['extras'] == extras


@needs_node
def test_web_and_desktop_have_the_same_sliders_and_presets():
    js = run_js({'settings': True})['settings']
    assert js['DEFAULTS'] == fs.DEFAULTS
    assert js['PRESETS'] == fs.PRESETS
    assert js['SLIDERS'] == [[name, [list(item) for item in items]] for name, items in fs.SLIDERS]
    assert js['MATCH_SLIDERS'] == [list(item) for item in fs.MATCH_SLIDERS]
