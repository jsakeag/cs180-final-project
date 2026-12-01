"""Ranking tests: simulated voters with known filter quality. Run from platform/:  .venv/bin/pytest tests"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from app import ranking as R  # noqa: E402


def make(n):
    return [dict(id=i, rating=R.START, games=0, wins=0, placed=False, above=None, below=None) for i in range(n)]


def add(subs, s):
    R.start_placement(s, subs)
    subs.append(s)


def spearman(a, b):
    import numpy as np
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def vote(true, a, b, rng):
    """A voter who prefers the better filter, Bradley-Terry style (true quality in Elo points)."""
    return a['id'] if rng.random() < R.expected(true[a['id']], true[b['id']]) else b['id']


def test_placement_is_binary_search():
    rng = random.Random(0)
    subs = []
    for s in make(16):
        add(subs, s)
    for i, s in enumerate(subs):                    # place all, a perfect voter, true order = id
        s['rating'] = R.START
    true = {s['id']: 2000 - 40 * s['id'] for s in subs}
    votes = 0
    while any(not s['placed'] for s in subs):
        pair = R.pick_matchup(subs, set(), rng=rng)
        a, b = pair
        R.record(a, b, a['id'] if true[a['id']] > true[b['id']] else b['id'], subs)
        votes += 1
        assert votes < 16 * 6
    order = [s['id'] for s in R.ranking(subs)]
    assert order == sorted(order)                   # perfect voter -> perfect ranking
    assert votes <= 16 * 4                          # about log2(n) votes each


def test_new_entry_lands_in_the_right_place():
    rng = random.Random(1)
    subs = make(10)
    for i, s in enumerate(subs):
        s.update(placed=True, rating=2000 - 50 * i)
    late = dict(id=99, rating=R.START, games=0, wins=0, placed=False, above=None, below=None)
    add(subs, late)
    true_rank = 4                                    # better than ids 4.., worse than 0..3
    while not late['placed']:
        opp = R.placement_opponent(late, subs)
        win = opp['id'] >= true_rank
        R.record(late, opp, late['id'] if win else opp['id'], subs)
    assert late['games'] <= 4
    assert [s['id'] for s in R.ranking(subs)].index(99) == true_rank


def test_noisy_voters_recover_the_order():
    rng = random.Random(2)
    true = {i: 1500 + 400 * rng.gauss(0, 1) for i in range(20)}
    subs = []
    for s in make(20):
        add(subs, s)
    for _ in range(1500):                            # many voters, each one vote
        a, b = R.pick_matchup(subs, set(), rng=rng)
        R.record(a, b, vote(true, a, b, rng), subs)
    assert all(s['placed'] for s in subs)
    got = {s['id']: s['rating'] for s in subs}
    assert spearman([true[i] for i in range(20)], [got[i] for i in range(20)]) > .85


def test_skip_changes_nothing():
    subs = make(2)
    for s in subs:
        s['placed'] = True
    before = [dict(s) for s in subs]
    R.record(subs[0], subs[1], None, subs)
    assert subs == before


def test_matchups_respect_seen_and_own():
    rng = random.Random(3)
    subs = make(4)
    for s in subs:
        s['placed'] = True
    own = {0}
    seen = set()
    pairs = []
    while (p := R.pick_matchup(subs, seen, own, rng)) is not None:
        a, b = p
        assert 0 not in (a['id'], b['id'])
        key = frozenset((a['id'], b['id']))
        assert key not in seen
        seen.add(key)
        pairs.append(key)
    assert len(pairs) == 3                           # every pair of {1, 2, 3} once


def test_elo_is_zero_sum_and_favours_upsets():
    a = dict(id=1, rating=1600., games=20, wins=0, placed=True, above=None, below=None)
    b = dict(id=2, rating=1400., games=20, wins=0, placed=True, above=None, below=None)
    R.record(a, b, 2, [a, b])                        # upset
    assert abs((a['rating'] + b['rating']) - 3000) < 1e-9
    assert 1400 + 14 < b['rating'] < 1400 + 20
