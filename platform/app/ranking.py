"""Ranking: Elo for 1v1 votes, with Beli-style placement of new submissions.

Placement: a new submission is inserted into the day's ranking by binary
search. It remembers its bounds: `above`, the lowest-ranked submission it lost
to, and `below`, the highest-ranked one it beat. Its window is whatever is
ranked between them right now (so the window stays right as others are placed
or move), and each vote compares it with the middle of that window. When the
window is empty it's placed, and its rating starts between its bounds. After
that, ordinary Elo applies to both sides.

Everything here is plain functions on dicts, so it can be tested without the
web app or database. A submission dict has: id, rating, games, wins, placed
(bool), above, below (ids or None).
"""
import random

START = 1500.
GAP = 50.                       # rating step when placed above the top or below the bottom


def expected(ra, rb):
    return 1 / (1 + 10 ** ((rb - ra) / 400))


def k_factor(games):
    return 40. if games < 10 else 20.


def ranking(subs):
    """Placed submissions, best first."""
    return sorted((s for s in subs if s['placed']), key=lambda s: (-s['rating'], s['id']))


def start_placement(sub, subs):
    """Open a new submission's placement (placed at once if it's the first)."""
    others = ranking([s for s in subs if s['id'] != sub['id']])
    sub.update(placed=not others, above=None, below=None, rating=START)


def _window(sub, subs):
    """-> (ranked others, start, end): the window is ranked[start:end]."""
    ranked = ranking([s for s in subs if s['id'] != sub['id']])
    ids = [s['id'] for s in ranked]
    start = ids.index(sub['above']) + 1 if sub['above'] in ids else 0
    end = ids.index(sub['below']) if sub['below'] in ids else len(ranked)
    return ranked, start, max(start, end)


def placement_opponent(sub, subs):
    """The submission a placing submission should face next (middle of its window), or None."""
    ranked, start, end = _window(sub, subs)
    return ranked[(start + end) // 2] if end > start else None


def _finish_placement(sub, subs):
    ranked, start, _ = _window(sub, subs)
    above = ranked[start - 1]['rating'] if start > 0 else None
    below = ranked[start]['rating'] if start < len(ranked) else None
    if above is not None and below is not None:
        sub['rating'] = (above + below) / 2
    elif above is not None:
        sub['rating'] = above - GAP
    elif below is not None:
        sub['rating'] = below + GAP
    else:
        sub['rating'] = START
    sub['placed'] = True


def record(a, b, winner, subs):
    """Apply one vote between submissions a and b (dicts, updated in place). winner: a['id'], b['id'] or None (skip)."""
    if winner is None:
        return
    a_won = winner == a['id']
    for s, won in ((a, a_won), (b, not a_won)):
        s['games'] += 1
        s['wins'] += int(won)
    placing = [s for s in (a, b) if not s['placed']]
    if placing:
        # Only the placing side moves; its opponent is an established reference point.
        for s in placing:
            other = b if s is a else a
            if not other['placed']:
                continue                            # two unplaced: just counted
            if (s is a) == a_won:
                s['below'] = other['id']
            else:
                s['above'] = other['id']
            if placement_opponent(s, subs) is None:
                _finish_placement(s, subs)
        return
    ea = expected(a['rating'], b['rating'])
    sa = 1. if a_won else 0.
    ka, kb = k_factor(a['games'] - 1), k_factor(b['games'] - 1)
    a['rating'] += ka * (sa - ea)
    b['rating'] += kb * ((1 - sa) - (1 - ea))


def pick_matchup(subs, seen, own=(), rng=random):
    """Choose the next pair for one voter -> (a, b) or None if they've seen everything.

    subs: the day's ready submissions. seen: set of frozenset({id, id}) pairs this voter
    already voted on. own: ids the voter made (never shown to them).
    1. A submission still being placed, against the middle of its window.
    2. Otherwise a submission with few games, against the closest rating not yet seen.
    """
    pool = [s for s in subs if s['id'] not in set(own)]
    if len(pool) < 2:
        return None

    def fresh(x, y):
        return x['id'] != y['id'] and frozenset((x['id'], y['id'])) not in seen

    for s in sorted((s for s in pool if not s['placed']), key=lambda s: (s['games'], s['id'])):
        opp = placement_opponent(s, subs)
        if opp is not None and opp['id'] not in set(own) and fresh(s, opp):
            return _shuffle(s, opp, rng)
    for s in sorted(pool, key=lambda s: (s['games'], rng.random())):
        others = [o for o in pool if fresh(s, o)]
        if others:
            o = min(others, key=lambda o: (abs(o['rating'] - s['rating']), rng.random()))
            return _shuffle(s, o, rng)
    return None


def _shuffle(x, y, rng):
    return (x, y) if rng.random() < .5 else (y, x)
