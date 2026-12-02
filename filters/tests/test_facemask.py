"""Tests for facemask.py and face-masked layers. Run from filters/:  python3 -m pytest tests

Uses saved face mesh landmarks of the Kodak test image kodim04 (768 x 512), so no detection runs.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import facemask as M  # noqa: E402
import layers as L  # noqa: E402

SHAPE = (768, 512)
PTS = np.load(HERE / 'fixtures' / 'kodim04_face.npy')
IRIS_CENTRES = [468, 473]


def full(spec, pts=PTS, shape=SHAPE):
    m, box = M.face_mask(shape, pts, spec)
    out = np.zeros(shape, 'float32')
    out[box] = m
    return out


def at(mask, i, pts=PTS):
    x, y = np.round(pts[i]).astype(int)
    return mask[y, x]


def test_parse():
    assert M.parse('lips') == {'face': ['lips'], 'feather': M.DEFAULT_FEATHER, 'grow': 0., 'invert': False}
    assert M.parse('background')['invert'] and not M.parse({'face': 'background', 'invert': True})['invert']
    for bad in ['ears', {'face': []}, {'face': ['lips', 'tail']}]:
        with pytest.raises(ValueError):
            M.parse(bad)


@pytest.mark.parametrize('region', list(M.REGIONS))
def test_every_region_draws_in_range(region):
    m = full({'face': region, 'feather': .05})
    assert 0 <= m.min() and m.max() <= 1 and m.sum() > 50


def test_regions_land_on_the_right_features():
    face, skin, eyes, irises = (full({'face': r, 'feather': 0}) for r in ['face', 'skin', 'eyes', 'irises'])
    for i in IRIS_CENTRES:
        assert at(face, i) == 1 and at(skin, i) == 0 and at(eyes, i) == 1 and at(irises, i) == 1
    lips, mouth = full({'face': 'lips', 'feather': 0}), full({'face': 'mouth', 'feather': 0})
    assert (lips * mouth).sum() < .05 * mouth.sum()            # lips are a ring around the mouth
    both = full({'face': ['lips', 'mouth'], 'feather': 0})
    assert both.sum() > .95 * (lips.sum() + mouth.sum())       # listing both keeps the mouth
    assert (skin * lips).sum() < .05 * lips.sum()
    assert (irises * (1 - eyes)).sum() < .5 * irises.sum()     # irises mostly inside the eyes


def test_parse_is_idempotent():
    for spec in ['background', {'face': 'background', 'invert': True}, 'lips', {'face': ['lips', 'eyes'], 'grow': .1}]:
        once = M.parse(spec)
        assert M.parse(once) == once, spec


def test_background_layer_covers_the_background():
    # Regression: Stack parsed the mask and face_mask() parsed it again, flipping 'background' back to the face.
    img = np.full(SHAPE + (3,), .5, 'float32')
    out = L.Stack({'layers': [{'type': 'solid', 'color': '#000000', 'mask': {'face': 'background', 'feather': 0}}]})(img, PTS)
    x, y = np.round(PTS[1]).astype(int)                      # nose tip: untouched
    assert np.allclose(out[y, x], .5) and out[5, 5].max() == 0


def test_background_is_the_inverted_face():
    assert np.allclose(full('face') + full('background'), 1, atol=1e-6)


def test_grow_and_shrink():
    base, grown, shrunk = (full({'face': 'face', 'feather': 0, 'grow': g}) for g in (0, .2, -.2))
    assert grown.sum() > base.sum() > shrunk.sum()
    assert (shrunk * (1 - base)).sum() == 0


def test_sizes_scale_with_the_face():
    small = full({'face': 'face', 'feather': .1, 'grow': .1})
    big = full({'face': 'face', 'feather': .1, 'grow': .1}, PTS * 2, (SHAPE[0] * 2, SHAPE[1] * 2))
    assert abs(big.sum() / small.sum() - 4) < .05


def test_face_off_screen():
    m, box = M.face_mask(SHAPE, PTS + 5000, 'lips')
    assert m.size == 0
    m, box = M.face_mask(SHAPE, PTS + 5000, 'background')
    assert m.shape == SHAPE and m.min() == 1


def test_masked_layer_only_touches_its_region():
    img = np.random.default_rng(0).random(SHAPE + (3,), dtype='float32')
    stack = L.Stack({'layers': [{'type': 'solid', 'blend': 'normal', 'color': '#00ff00',
                                 'mask': {'face': 'lips', 'feather': 0}}]})
    out = stack(img, PTS)
    lips = full({'face': 'lips', 'feather': 0})
    changed = np.abs(out - img).max(-1) > 1e-6
    assert changed[lips > .99].all() and not changed[lips == 0].any()
    assert np.allclose(out[lips == 1], [0, 1, 0])
    assert np.array_equal(stack(img), img)                     # no face: masked layer skipped


def test_inverted_mask_without_face_covers_everything():
    img = np.full(SHAPE + (3,), .5, 'float32')
    out = L.Stack({'layers': [{'type': 'solid', 'color': '#000000', 'mask': 'background'}]})(img)
    assert out.max() == 0


def test_bad_mask_in_stack_rejected():
    with pytest.raises(ValueError, match='layer 0'):
        L.check_stack({'layers': [{'type': 'solid', 'mask': 'ears'}]})


@pytest.mark.parametrize('name', ['glam', 'portrait'])
def test_masked_starter_stacks(name):
    stack = L.Stack(L.load_stack(HERE.parent / 'stacks' / f'{name}.json'))
    assert stack.needs_face
    img = np.random.default_rng(1).random(SHAPE + (3,), dtype='float32')
    out = stack(img, PTS)
    assert out.shape == img.shape and 0 <= out.min() and out.max() <= 1
    assert np.abs(out - stack(img)).mean() > 1e-3             # the face changes the result
