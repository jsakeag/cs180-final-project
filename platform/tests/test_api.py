"""Web app tests (temporary data dir, fixed clock). Run from platform/:  .venv/bin/pytest tests"""
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / 'platform'))
sys.path.insert(0, str(ROOT / 'filters'))

TODAY = dt.date(2026, 12, 3)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv('FILTERS_DATA', str(tmp_path))
    monkeypatch.setenv('FILTERS_SECRET', 'test-secret')
    monkeypatch.setenv('FILTERS_PHOTOS', 'person_01,person_02,parrots,lighthouse')   # 4 of the 30: quick renders
    for m in [m for m in sys.modules if m == 'app' or m.startswith('app.')]:
        del sys.modules[m]
    from app import config as C
    from app import main as M
    monkeypatch.setattr(C, 'today', lambda: TODAY)
    from fastapi.testclient import TestClient
    with TestClient(M.app) as client, C.closing() as db:
        db.execute("INSERT INTO prompts VALUES (?, 'Golden hour'), (?, 'Rainy day'), ('2026-11-01', 'Old one')",
                   (TODAY.isoformat(), (TODAY - dt.timedelta(days=1)).isoformat()))
        db.execute("INSERT INTO invites VALUES ('CS180', 5, '')")
        yield client, C, M


def join(client, name):
    r = client.post('/join', data={'name': name})
    assert r.status_code == 200
    import re
    m = re.search(r'<pre class="token">([^<]+)</pre>', r.text)
    return m.group(1) if m else None


def bundle_json(title='Test', **parts):
    import bundle as B
    filters = ROOT / 'filters'
    parts = parts or {'look': filters / 'looks' / 'golden.json'}
    return json.dumps(B.make(title, **parts))


def upload(client, token, text):
    return client.post('/api/submissions', content=text, headers={'Authorization': f'Bearer {token}'})


def test_pages(env):
    client, C, M = env
    for path in ['/', '/archive', '/join', f'/day/{TODAY}', f'/vote/{TODAY}']:
        assert client.get(path).status_code == 200, path
    assert client.get('/day/2026-11-01').status_code == 200
    assert client.get('/vote/2026-11-01', follow_redirects=False).status_code == 303   # closed -> results
    assert client.get('/day/1999-01-01').status_code == 404


def test_static_files_are_revalidated(env):
    client, C, M = env
    r = client.get('/static/editor/make.js')
    assert r.status_code == 200 and r.headers['cache-control'] == 'no-cache' and r.headers.get('etag')
    assert client.get('/static/editor/make.js', headers={'If-None-Match': r.headers['etag']}).status_code == 304


def test_old_studio_links_go_to_the_editor(env):
    client, C, M = env
    assert '/studio' not in client.get('/').text
    for path in ['/studio', '/studio/', '/studio/app.js']:
        r = client.get(path, follow_redirects=False)
        assert r.status_code == 301 and r.headers['location'] == '/make', path


def test_api_looks(env):
    client, C, M = env
    looks = client.get('/api/looks').json()
    assert looks and all(f['format'] == 'photofilter-1' and 'source' not in f for f in looks)
    assert 'golden' in {f['name'] for f in looks}
    page = client.get('/make').text
    assert 'id="look-strip"' in page and 'Golden hour · ' in page and ' Left' in page     # Post it to: prompt + time left


def test_join(env):
    client, C, M = env
    assert join(client, 'Ada') is not None                  # no invite code needed
    assert join(client, 'ada') is None                      # name taken (case-insensitive)
    assert join(client, 'B') is None                        # too short
    with C.closing() as db:
        assert 'token' not in db.execute('SELECT * FROM makers').fetchone().keys()


def test_submit_with_just_a_name(env):
    """The editor's flow with no sign-in: ?name= creates the maker on the first upload and signs the browser in."""
    client, C, M = env
    client.cookies.clear()
    b = bundle_json('First')
    assert client.post('/api/submissions', content=b).status_code == 401          # no name, no sign-in
    r = client.post('/api/submissions', params={'name': '  Grace   Hopper '}, content=b)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['name'] == 'Grace Hopper' and body['token']
    assert 'Posting as <strong>Grace Hopper</strong>' in client.get('/make').text                   # cookie set
    r = client.post('/api/submissions', content=bundle_json('Second'))            # now signed in: no name needed
    assert r.status_code == 200 and 'token' not in r.json()
    client.cookies.clear()
    r = client.post('/api/submissions', params={'name': 'grace hopper'}, content=b)
    assert r.status_code == 409                                                    # taken
    assert client.post('/login', data={'token': body['token']}, follow_redirects=False).status_code == 303


def test_per_ip_limits(env, monkeypatch):
    client, C, M = env
    monkeypatch.setattr(C, 'PER_IP_PER_DAY', 2)
    monkeypatch.setattr(C, 'NEW_NAMES_PER_IP_PER_DAY', 3)
    for i, name in enumerate(['Ann', 'Bea']):
        client.cookies.clear()
        assert client.post('/api/submissions', params={'name': name}, content=bundle_json(f'F{i}')).status_code == 200
    client.cookies.clear()
    r = client.post('/api/submissions', params={'name': 'Cat'}, content=bundle_json('F3'))
    assert r.status_code == 429 and 'one place' in r.json()['detail']             # 3rd filter from this address
    assert join(client, 'Dot') is not None                                         # 3rd new name: allowed
    assert join(client, 'Eve') is None                                             # 4th: too many


def test_old_database_gets_new_columns(tmp_path, monkeypatch):
    import sqlite3
    monkeypatch.setenv('FILTERS_DATA', str(tmp_path))
    db = sqlite3.connect(tmp_path / 'filters.db')
    db.executescript("""CREATE TABLE makers (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
        token_hash TEXT NOT NULL UNIQUE, invite TEXT NOT NULL, voter TEXT, created TEXT NOT NULL);
        CREATE TABLE submissions (id INTEGER PRIMARY KEY, maker INTEGER NOT NULL, day TEXT NOT NULL, title TEXT NOT NULL,
        parts TEXT NOT NULL, uses_face INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'ready', rating REAL NOT NULL
        DEFAULT 1500, games INTEGER NOT NULL DEFAULT 0, wins INTEGER NOT NULL DEFAULT 0, placed INTEGER NOT NULL
        DEFAULT 0, above INTEGER, below INTEGER, created TEXT NOT NULL);""")
    db.close()
    for m in [m for m in sys.modules if m == 'app' or m.startswith('app.')]:
        del sys.modules[m]
    from app import config as C
    C.init()
    C.init()                                                                       # idempotent
    with C.closing() as db:
        for t in ('makers', 'submissions'):
            assert 'ip' in {r['name'] for r in db.execute(f'PRAGMA table_info({t})')}


def test_upload_and_render(env):
    client, C, M = env
    token = join(client, 'Ada')
    assert upload(client, 'wrong', bundle_json()).status_code == 401
    r = upload(client, token, bundle_json('Golden', look=ROOT / 'filters/looks/golden.json',
                                          stack=ROOT / 'filters/stacks/cat.json'))
    assert r.status_code == 200, r.text
    sid = r.json()['id']
    for p in C.PHOTO_NAMES:
        assert (C.SUBS / str(sid) / f'{p}.jpg').exists()
    saved = json.loads((C.SUBS / str(sid) / 'bundle.json').read_text())
    assert 'source' not in saved['look'] and saved['stack']['layers'][0]['path'].startswith('asset:')
    page = client.get(f'/f/{sid}')
    assert page.status_code == 200 and 'Golden' in page.text
    cube = (C.SUBS / str(sid) / 'look.cube').read_text().splitlines()           # the look as a LUT, linked on the page
    assert f'/media/{sid}/look.cube' in page.text and 'LUT_3D_SIZE 33' in cube
    rows = np.array([l.split() for l in cube if l[:1].isdigit()], float)
    assert rows.shape == (33 ** 3, 3) and rows.min() >= 0 and rows.max() <= 1 and np.ptp(rows) > .5
    with C.closing() as db:
        s = db.execute('SELECT * FROM submissions WHERE id = ?', (sid,)).fetchone()
        assert s['uses_face'] == 1 and s['placed'] == 1 and s['parts'] == 'look,stack'


def test_upload_rejects_bad_bundles(env):
    client, C, M = env
    token = join(client, 'Ada')
    good = json.loads(bundle_json())
    bad = dict(good, look=dict(good['look'], controls={'strength': 7}))
    r = upload(client, token, json.dumps(bad))
    assert r.status_code == 422 and 'strength' in r.json()['detail']
    assert upload(client, token, '{not json').status_code == 422
    assert upload(client, token, 'x' * 2_100_000).status_code == 413
    sneaky = dict(good, look=None, stack={'layers': [{'type': 'image', 'path': '/etc/passwd'}]})
    r = upload(client, token, json.dumps(sneaky))
    assert r.status_code == 422 and 'asset' in r.json()['detail']


def test_upload_limits(env, monkeypatch):
    client, C, M = env
    token = join(client, 'Ada')
    monkeypatch.setattr(C, 'PER_MAKER_PER_DAY', 1)
    assert upload(client, token, bundle_json('One')).status_code == 200
    assert upload(client, token, bundle_json('Two')).status_code == 429
    monkeypatch.setattr(C, 'today', lambda: dt.date(2027, 1, 1))     # a day without a prompt
    assert upload(client, token, bundle_json('Three')).status_code == 409


def seed(C, n, day=TODAY.isoformat(), maker_voter=None):
    """n ready submissions without rendering (voting tests)."""
    with C.closing() as db:
        import secrets
        db.execute("INSERT INTO makers (name, token_hash, invite, voter, created) VALUES (?, ?, 'x', ?, 'now')",
                   ('Seed ' + secrets.token_hex(3), secrets.token_hex(8), maker_voter))
        mid = db.execute('SELECT max(id) FROM makers').fetchone()[0]
        for i in range(n):
            db.execute("INSERT INTO submissions (maker, day, title, parts, uses_face, placed, created) "
                       "VALUES (?, ?, ?, 'look', 0, ?, 'now')", (mid, day, f'S{i}', int(i == 0)))
        return [r[0] for r in db.execute('SELECT id FROM submissions WHERE maker = ? ORDER BY id', (mid,))]


def test_voting_flow(env):
    client, C, M = env
    ids = seed(C, 4)
    client.get(f'/vote/{TODAY}')                              # sets the voter cookie
    seen = set()
    while True:
        m = client.get('/api/matchup', params={'day': TODAY.isoformat()}).json()
        if m['done']:
            break
        pair = frozenset((m['a']['id'], m['b']['id']))
        assert pair not in seen
        seen.add(pair)
        r = client.post('/api/vote', json={'day': TODAY.isoformat(), 'a': m['a']['id'], 'b': m['b']['id'],
                                           'winner': min(pair), 'photo': m['photo']})
        assert r.status_code == 200, r.text
    assert len(seen) == 6                                     # every pair once
    again = client.post('/api/vote', json={'day': TODAY.isoformat(), 'a': ids[0], 'b': ids[1], 'winner': ids[0],
                                           'photo': 'parrots'})
    assert again.status_code == 409
    with C.closing() as db:
        rows = {r['id']: r for r in db.execute('SELECT * FROM submissions')}
        assert all(r['placed'] for r in rows.values())
        assert rows[ids[0]]['rating'] == max(r['rating'] for r in rows.values())   # lowest id always won


def test_no_voting_on_own_or_closed(env):
    client, C, M = env
    client.get('/')                                           # cookie
    voter = M.voter_id(type('R', (), {'cookies': client.cookies})())
    mine = seed(C, 2, maker_voter=voter)
    others = seed(C, 1)
    m = client.get('/api/matchup', params={'day': TODAY.isoformat()}).json()
    assert m['done']                                          # only one filter that isn't mine
    r = client.post('/api/vote', json={'day': TODAY.isoformat(), 'a': mine[0], 'b': others[0], 'winner': mine[0],
                                       'photo': 'parrots'})
    assert r.status_code == 403
    old = seed(C, 2, day='2026-11-01')
    r = client.post('/api/vote', json={'day': '2026-11-01', 'a': old[0], 'b': old[1], 'winner': old[0],
                                       'photo': 'parrots'})
    assert r.status_code == 409


def test_joining_links_the_browser(env):
    client, C, M = env
    client.cookies.clear()
    join(client, 'Ada')                                       # straight to /join, no earlier visit
    voter = M.voter_id(type('R', (), {'cookies': client.cookies})())
    with C.closing() as db:
        assert voter and db.execute('SELECT voter FROM makers').fetchone()[0] == voter


def test_votes_need_a_cookie(env):
    client, C, M = env
    ids = seed(C, 2)
    client.cookies.clear()
    r = client.post('/api/vote', json={'day': TODAY.isoformat(), 'a': ids[0], 'b': ids[1], 'winner': ids[0],
                                       'photo': 'parrots'})
    assert r.status_code == 403
    client.cookies.set('voter', 'forged.000')
    assert client.post('/api/vote', json={'day': TODAY.isoformat(), 'a': ids[0], 'b': ids[1], 'winner': ids[0],
                                          'photo': 'parrots'}).status_code == 403


def test_web_editor_flow(env):
    """Join -> signed in by cookie -> submit a web-editor bundle with no token, as make.js does."""
    client, C, M = env
    token = join(client, 'Ada')
    page = client.get('/make')
    assert page.status_code == 200 and 'Posting as <strong>Ada</strong>' in page.text
    starters = client.get('/api/starters').json()
    film = next(s for s in starters if s['name'] == 'film')
    assert all(L['type'] != 'image' and 'path' not in L for s in starters for L in s['layers'])
    assert any(L['type'] == 'paint' and L['_b64'] for s in starters for L in s['layers'])     # cat
    assert any('mask' in L for s in starters for L in s['layers'])        # glam / portrait
    import base64, io
    from PIL import Image
    buf = io.BytesIO()
    Image.new('RGBA', (64, 64), (255, 200, 0, 128)).save(buf, 'PNG')
    layers = film['layers'] + [{'type': 'image', 'blend': 'screen', 'opacity': .5, 'visible': True,
                                'path': 'asset:texture_4.png'}]
    b = {'format': 'filter-bundle-1', 'title': 'From the web', 'look': None, 'lens': None,
         'stack': {'format': 'layerstack-1', 'name': 'From the web', 'layers': layers},
         'assets': {'texture_4.png': base64.b64encode(buf.getvalue()).decode()}}
    r = client.post('/api/submissions', json=b)
    assert r.status_code == 200, r.text
    page = client.get(f"/f/{r.json()['id']}")
    assert page.status_code == 200 and 'look.cube' not in page.text           # no colour look: no LUT
    client.cookies.clear()
    assert client.post('/api/submissions', json=b).status_code == 401
    r = client.post('/login', data={'token': token}, follow_redirects=False)
    assert r.status_code == 303 and r.headers['location'] == '/make'
    assert 'Posting as <strong>Ada</strong>' in client.get('/make').text
    assert client.post('/login', data={'token': 'nope'}).text.count('match anyone') == 1


def test_forged_maker_cookie(env):
    client, C, M = env
    join(client, 'Ada')
    client.cookies.set('maker', '1.0000')
    assert 'Posting as' not in client.get('/make').text


def test_face_regions_export_matches_python():
    """static/editor/face_regions.json must match filters/facemask.py (re-run tools_export_faces.py if not)."""
    sys.path.insert(0, str(ROOT / 'platform'))
    import tools_export_faces as T
    saved = json.loads((ROOT / 'platform/app/static/editor/face_regions.json').read_text())
    assert saved == json.loads(json.dumps(T.regions()))
    mesh = json.loads((ROOT / 'platform/app/static/editor/mesh.json').read_text())
    assert mesh == json.loads(json.dumps(T.mesh()))
    paint = json.loads((ROOT / 'platform/app/static/editor/paint.json').read_text())
    assert paint == json.loads(json.dumps(T.paint()))
    import numpy as np
    for name in ('person_01', 'person_02'):
        pts = json.loads((ROOT / f'filters/testphotos/{name}_face.json').read_text())
        assert np.abs(np.array(pts) - np.load(ROOT / f'filters/testphotos/{name}_face.npy')).max() < .01


def test_web_submit_with_face_masks(env):
    """A masked starter (as the editor sends it, masks normalised to lists) renders and is marked uses_face."""
    client, C, M = env
    join(client, 'Ada')
    glam = next(s for s in client.get('/api/starters').json() if s['name'] == 'portrait')
    layers = []
    for L in glam['layers']:
        L = dict(L)
        if 'mask' in L:
            m = L['mask'] if isinstance(L['mask'], dict) else {'face': L['mask']}
            L['mask'] = {'face': [m['face']] if isinstance(m['face'], str) else m['face'],
                         'feather': m.get('feather', .04), 'grow': m.get('grow', 0), 'invert': bool(m.get('invert'))}
        layers.append(L)
    b = {'format': 'filter-bundle-1', 'title': 'Masked', 'look': None, 'lens': None,
         'stack': {'format': 'layerstack-1', 'name': 'Masked', 'layers': layers}, 'assets': {}}
    r = client.post('/api/submissions', json=b)
    assert r.status_code == 200, r.text
    with C.closing() as db:
        assert db.execute('SELECT uses_face FROM submissions WHERE id = ?', (r.json()['id'],)).fetchone()[0] == 1
    bad = json.loads(json.dumps(b))
    bad['stack']['layers'][0]['mask']['face'] = ['ears']
    assert client.post('/api/submissions', json=bad).status_code == 422


def test_test_photo_set():
    """filters/testphotos: 30 photos, half people (with face landmarks) and half not, every file present, credits on every photo."""
    photos = json.loads((ROOT / 'filters/testphotos/photos.json').read_text())
    assert len(photos) == 30 and sum(p['face'] for p in photos) == 15
    d = ROOT / 'filters/testphotos'
    for p in photos:
        assert (d / f"{p['name']}.jpg").exists() and (d / f"{p['name']}_thumb.jpg").exists()
        assert p['author'] and p['url'].startswith('https://') and p['license']
        if p['face']:
            assert (d / f"{p['name']}_face.npy").exists() and (d / f"{p['name']}_face.json").exists()


def test_credits_page(env):
    client, C, M = env
    r = client.get('/credits')
    assert r.status_code == 200 and 'Unsplash' in r.text and 'Kodak' in r.text and 'Kaggle' in r.text


def test_big_lens_drags_are_clipped_not_rejected(env):
    """Regression: dragging the mesh far gave offsets past +-2 and the upload failed ("lens.offsets: numbers must be
    finite and in [-2, 2]"). They're clipped now; only non-numbers are rejected."""
    client, C, M = env
    join(client, 'Ada')
    off = [[0, 0]] * 478
    off[152] = [0, 3.7]
    lens = {'format': 'facelens-1', 'name': 'big_eyes', 'ops': [], 'offsets': off}
    b = {'format': 'filter-bundle-1', 'title': 'Long chin', 'look': None, 'lens': lens, 'stack': None, 'assets': {}}
    r = client.post('/api/submissions', json=b)
    assert r.status_code == 200, r.text
    saved = json.loads((C.SUBS / str(r.json()['id']) / 'bundle.json').read_text())
    assert saved['lens']['offsets'][152] == [0, 2]
    bad = json.loads(json.dumps(b)); bad['lens']['offsets'][3] = [None, 0]
    assert client.post('/api/submissions', json=bad).status_code == 422


def test_no_daily_filter_limit_by_default(env):
    client, C, M = env
    assert C.PER_MAKER_PER_DAY == 0 and C.PER_IP_PER_DAY == 0
    join(client, 'Ada')
    for i in range(5):                                   # more than the old limits of 3 per name
        assert client.post('/api/submissions', content=bundle_json(f'F{i}')).status_code == 200


def test_try_it(env):
    client, C, M = env
    join(client, 'Ada')
    sid = client.post('/api/submissions', content=bundle_json('Tryable', stack=ROOT / 'filters/stacks/cat.json')).json()['id']
    r = client.get(f'/api/filters/{sid}/bundle')
    assert r.status_code == 200 and r.json()['maker'] == 'Ada' and r.json()['bundle']['title'] == 'Tryable'
    assert f'/make?try={sid}' in client.get(f'/f/{sid}').text and f'/make?try={sid}' in client.get(f'/day/{TODAY}').text
    with C.closing() as db:
        db.execute("UPDATE submissions SET status = 'hidden' WHERE id = ?", (sid,))
    assert client.get(f'/api/filters/{sid}/bundle').status_code == 404       # hidden filters can't be tried
    assert client.get('/api/filters/999/bundle').status_code == 404


def test_submit_left_label(env):
    client, C, M = env
    at = dt.datetime(2026, 12, 6, 15, 0, tzinfo=C.TZ)
    assert C.submit_left_label(at) == '9h'
    assert C.submit_left_label(at.replace(hour=23, minute=15)) == '45m'
