"""Tests for the face lens ops in facemesh.py, and the server's check of them (bundle.py).
Run from filters/:  python3 -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import bundle as B  # noqa: E402
import facemesh as fm  # noqa: E402

PTS = np.load(HERE / 'fixtures' / 'kodim04_face.npy')
F = fm.to_face(PTS, fm.face_frame(PTS))


def test_swirl_turns_points_around_its_centre():
    c = F[fm.GROUPS['nose']].mean(0)
    off = fm.eval_ops(F, [dict(type='swirl', at='nose', radius=.5, amount=1.2)])
    assert np.abs(off).max() > .05                                   # it moves the face
    np.testing.assert_allclose(np.linalg.norm(F + off - c, axis=1), np.linalg.norm(F - c, axis=1), atol=1e-4)


def test_swirl_direction_follows_the_sign():
    a = fm.eval_ops(F, [dict(type='swirl', at='nose', radius=.5, amount=1)])
    b = fm.eval_ops(F, [dict(type='swirl', at='nose', radius=.5, amount=-1)])
    assert not np.allclose(a, b)


@pytest.mark.parametrize('name', ['bubble_nose', 'pinched', 'twisted'])
def test_notebook_presets_move_the_face_and_pass_the_server_check(name):
    assert np.abs(fm.eval_ops(F, fm.PRESETS[name])).max() > .05
    lens = {'format': 'facelens-1', 'name': name, 'ops': fm.PRESETS[name], 'offsets': None}
    assert B.check_lens(lens)['ops'] == [dict(op) for op in fm.PRESETS[name]]


def test_server_rejects_a_swirl_out_of_range():
    with pytest.raises(B.BundleError):
        B.check_lens({'format': 'facelens-1', 'name': 'x', 'offsets': None,
                      'ops': [dict(type='swirl', at='nose', radius=.5, amount=40)]})
