"""The editor's colour engine (app/static/editor/look.js) renders like filters/photofilter.py.

Runs look.js in Node (skipped if node isn't installed). The sliders are turned into photofilter controls by
look.js itself (toControls), and the same controls go to photofilter.render, so this checks the port, not a
second copy of the mapping.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'filters'))
import photofilter as pf  # noqa: E402

NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(NODE is None, reason='node not installed')

PARAMS = dict(match_amt=70, match_light=90, match_color=60, exposure=15, contrast=40, fade=20, warmth=25, tint=-10,
              saturation=20, vibrance=30, shadow_hue=190, shadow_amt=30, highlight_hue=35, highlight_amt=25,
              clarity=40, texture=-20, grain=0, vignette=0, strength=90)
EXTRAS = {'zones': [.02, -.01, 0, .01, -.02],
          'hsl': {**{b: [0, 0, 0] for b in pf.HSL_BANDS}, 'blue': [10, .2, -.05], 'orange': [-5, -.1, .03]}}


def run_js(job):
    res = subprocess.run([NODE, str(HERE / 'look_js.mjs')], input=json.dumps(job), capture_output=True,
                         text=True, check=True)
    return json.loads(res.stdout)


def photo(h=48, w=64):
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    img = np.stack([.5 + .45 * np.sin(6 * xx + 1), .5 + .4 * np.cos(5 * yy), .3 + .6 * xx * yy], -1)
    img += np.random.default_rng(3).normal(0, .03, img.shape)
    return (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)


def rgba(img):
    return np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], -1)


def golden():
    return pf.load_filter(ROOT / 'filters' / 'looks' / 'golden.json')


def model_json(model):
    return {k: np.asarray(model[k]).tolist() for k in ('light', 'rgb', 'zones')}


def test_reference_stats_and_fit_match():
    img = photo()
    js = run_js({'fit': True, 'stats_of': True, 'rgba': rgba(img).ravel().tolist(),
                 'stats': golden()['stats']['global']})
    x = img.astype(np.float32) / 255
    py_stats = pf.reference_stats(pf.sample_pixels(x))
    for k in py_stats:
        assert np.allclose(js['stats'][k], py_stats[k], atol=1e-4), k
    py = pf.fit_model(pf.sample_pixels(x), golden()['stats']['global'])
    for k in ('light', 'rgb', 'zones'):
        assert np.allclose(js['fit'][k], py[k], atol=1e-4), k


def test_grade_matches_photofilter():
    model = pf.fit(photo().astype(np.float32) / 255, golden())['global']
    grid = np.random.default_rng(1).random((2000, 3)).astype(np.float32)
    js = run_js({'grid': grid.tolist(), 'params': PARAMS, 'model': model_json(model), 'extras': EXTRAS})
    c = js['controls']
    py = pf.render(grid, model, c, EXTRAS['hsl'], spatial=False)
    assert np.abs(np.asarray(js['grid']) - py).max() < 5e-4


def test_render_matches_photofilter():
    """Whole photo, including clarity / fine detail (grain and vignette are off: they're not photofilter's)."""
    img = photo()
    x = img.astype(np.float32) / 255
    model = pf.fit(x, golden())['global']
    js = run_js({'render': True, 'rgba': rgba(img).ravel().tolist(), 'w': img.shape[1], 'h': img.shape[0],
                 'params': PARAMS, 'model': model_json(model), 'extras': EXTRAS})
    py = (np.clip(pf.render(x, model, js['controls'], EXTRAS['hsl']), 0, 1) * 255 + .5).astype(int)
    exact = np.asarray(js['exact']).reshape(img.shape[0], img.shape[1], 4)[..., :3]
    fast = np.asarray(js['fast']).reshape(img.shape[0], img.shape[1], 4)[..., :3]
    assert np.abs(exact - py).max() <= 1
    # The live preview uses a 49^3 table: off by a level or two where a curve bends sharply.
    d = np.abs(fast - py)
    assert np.percentile(d, 99) <= 2 and d.max() <= 6


def test_reads_a_look_file():
    look = json.loads((ROOT / 'filters' / 'looks' / 'golden.json').read_text())
    look['controls'].update(exposure=.3, fade=.2, shadow_hue=190, shadow_amt=.3, mix=.9, zones=EXTRAS['zones'])
    look['hsl'] = EXTRAS['hsl']
    js = run_js({'look': look})['look']
    back = run_js({'params': js['settings'], 'extras': js['extras']})['controls']
    for k, v in look['controls'].items():
        assert np.allclose(back[k], v), k
    assert js['extras']['hsl'] == EXTRAS['hsl']


def test_colour_panel_bundle_looks_are_valid():
    """What the Colour panel submits passes bundle.py and renders as meant: a CS180 look is matched with its zones
    and HSL; sliders alone turn matching off; untouched sliders submit no look."""
    import bundle as B
    golden = json.loads((ROOT / 'filters' / 'looks' / 'golden.json').read_text())
    golden['controls']['zones'], golden['hsl'] = EXTRAS['zones'], EXTRAS['hsl']     # as make_filter.py can save
    sliders = dict(exposure=-15, warmth=-20, shadow_hue=210, shadow_amt=40, fade=30)
    looks = run_js({'panel': [{'look': golden}, {'params': sliders}, {}]})['panel']
    matched, plain, none = looks
    assert none is None
    for look in (matched, plain):
        b = B.validate({'format': B.FORMAT, 'title': 't', 'look': look})
        assert np.isfinite(B.Renderer(b)(photo().astype("float32") / 255)).all()
    assert matched['controls']['strength'] == pytest.approx(golden['controls'].get('strength', .85))
    assert matched['hsl'] == golden['hsl'] and matched['controls']['zones'] == golden['controls']['zones']
    assert plain['controls']['strength'] == 0
    assert plain['controls']['fade'] == pytest.approx(.3) and plain['controls']['shadow_amt'] == pytest.approx(.4)
