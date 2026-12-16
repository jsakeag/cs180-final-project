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
    """A new maker called `name`, signed in on this client (as the editor's first post does) -> their upload token,
    or None if the name is refused. Goes through the app's own name checks and limits."""
    import secrets
    from fastapi import HTTPException
    from app import config as C
    from app import main as M
    client.get('/')                                          # the voter cookie, as a browser would have
    voter = M.voter_id(type('R', (), {'cookies': client.cookies})())
    token = secrets.token_urlsafe(24)
    with C.closing() as db, C.transaction(db):
        try:
            M.check_new_name(db, M.clean_name(name), 'testclient')
        except HTTPException:
            return None
        mid = db.execute("INSERT INTO makers (name, token_hash, invite, voter, created, ip) VALUES (?, ?, '', ?, ?, ?)",
                         (M.clean_name(name), M.token_hash(token), voter, C.stamp(), 'testclient')).lastrowid
    client.cookies.set('maker', f'{mid}.{M._sign(f"maker:{mid}")}')
    return token


def bundle_json(title='Test', **parts):
    import bundle as B
    filters = ROOT / 'filters'
    parts = parts or {'look': filters / 'looks' / 'golden.json'}
    return json.dumps(B.make(title, **parts))


def upload(client, token, text):
    return client.post('/api/submissions', content=text, headers={'Authorization': f'Bearer {token}'})


def test_pages(env):
    client, C, M = env
    for path in ['/', '/make']:
        assert client.get(path).status_code == 200, path
    r = client.get(f'/vote/{TODAY}', follow_redirects=False)
    assert r.status_code == 301 and r.headers['location'] == '/'                       # voting is on the feed now


def test_about_page(env):
    client, C, M = env
    r = client.get('/about')
    assert r.status_code == 200 and 'Match a Look' in r.text and 'href="/about"' in client.get('/').text
    assert client.get('/static/about/image7.png').status_code == 200


def test_old_pages_are_gone(env):
    """The site is the feed, the editor and voting: the old pages redirect, and nothing links to them."""
    client, C, M = env
    for path in ['/archive', '/credits', '/join', f'/day/{TODAY}', '/day/2026-11-01']:
        r = client.get(path, follow_redirects=False)
        assert r.status_code == 301 and r.headers['location'] == '/', path
    r = client.get('/f/12', follow_redirects=False)
    assert r.status_code == 301 and r.headers['location'] == '/#f-12'                   # lands on the post
    assert client.post('/join', data={'name': 'Ada'}).status_code == 405
    for path in ['/', '/make']:
        page = client.get(path).text
        for gone in ('href="/archive', 'href="/credits', 'href="/join', 'href="/login', 'href="/day/', 'href="/f/'):
            assert gone not in page, (path, gone)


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
    assert 'id="look-strip"' in page and 'Today’s prompt: Golden hour' in page and ' Left' in page     # Post it to: prompt + time left


def test_new_names(env):
    client, C, M = env
    client.cookies.clear()
    r = client.post('/api/submissions', params={'name': 'Ada'}, content=bundle_json())
    assert r.status_code == 200 and r.json()['token']                  # no invite code needed
    client.cookies.clear()
    assert client.post('/api/submissions', params={'name': 'ada'}, content=bundle_json()).status_code == 409   # taken
    assert client.post('/api/submissions', params={'name': 'B'}, content=bundle_json()).status_code == 422     # too short
    with C.closing() as db:
        assert 'token' not in db.execute('SELECT * FROM makers').fetchone().keys()


def test_filter_requests(env):
    client, C, M = env
    page = client.get('/').text
    assert 'id="req-open"' in page and '<dialog' in page and 'Submit a request' in page
    r = client.post('/api/requests', json={'text': '  A 2003 point-and-shoot,\n flash on ', 'name': ' Dee '})
    assert r.status_code == 200 and r.json()['ok']
    assert client.post('/api/requests', json={'text': 'hi'}).status_code == 422                # too short
    assert client.post('/api/requests', json={'text': 'x' * 281}).status_code == 422           # too long
    assert client.post('/api/requests', content='nope').status_code == 422
    with C.closing() as db:
        row = db.execute('SELECT text, name, voter FROM requests').fetchone()
    assert row['text'] == 'A 2003 point-and-shoot, flash on' and row['name'] == 'Dee' and row['voter']
    for i in range(C.REQUESTS_PER_HOUR_IP - 1):
        assert client.post('/api/requests', json={'text': f'request {i}'}).status_code == 200
    assert client.post('/api/requests', json={'text': 'one too many'}).status_code == 429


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
    assert upload(client, body['token'], bundle_json('Third')).status_code == 200  # the token works for submit.py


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


def test_upload_is_checked_not_rendered(env):
    """An upload is validated and stored as its bundle; nothing is rendered on the server (pages draw filters in the
    browser, on the viewer's webcam or photo)."""
    client, C, M = env
    token = join(client, 'Ada')
    assert upload(client, 'wrong', bundle_json()).status_code == 401
    r = upload(client, token, bundle_json('Golden', look=ROOT / 'filters/looks/golden.json',
                                          stack=ROOT / 'filters/stacks/cat.json'))
    assert r.status_code == 200, r.text
    sid = r.json()['id']
    assert sorted(f.name for f in (C.SUBS / str(sid)).iterdir()) == ['bundle.json', 'meta.json']   # no previews, no LUT
    saved = json.loads((C.SUBS / str(sid) / 'bundle.json').read_text())
    assert 'source' not in saved['look'] and saved['stack']['layers'][0]['path'].startswith('asset:')
    assert r.json()['url'].endswith(f'/#f-{sid}')
    page = client.get('/').text                                                 # in the feed, drawn live
    assert f'id="f-{sid}"' in page and 'Golden' in page and f'data-filter="{sid}"' in page
    assert '<img' not in page and '/photos/' not in page and '/static/editor/live.js' in page
    assert client.get(f'/api/filters/{sid}/bundle').json()['bundle']['title'] == 'Golden'     # what the page draws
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


def test_first_post_links_the_browser(env):
    client, C, M = env
    client.cookies.clear()
    client.get('/make')                                       # the editor sets the voter cookie
    assert client.post('/api/submissions', params={'name': 'Ada'}, content=bundle_json()).status_code == 200
    voter = M.voter_id(type('R', (), {'cookies': client.cookies})())
    with C.closing() as db:
        assert voter and db.execute('SELECT voter FROM makers').fetchone()[0] == voter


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
    assert (C.SUBS / str(r.json()['id']) / 'bundle.json').exists()
    client.cookies.clear()
    assert client.post('/api/submissions', json=b).status_code == 401
    assert upload(client, token, json.dumps(b)).status_code == 200            # the token still works (submit.py)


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


def test_no_test_photos_on_the_site(env):
    """Filters are drawn on the viewer's webcam or photo: the site serves no test photos (dev pages excepted)."""
    client, C, M = env
    assert client.get('/photos/person_01.jpg').status_code == 404
    assert 'never uploaded' in client.get('/').text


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
    assert f'/make?try={sid}' in client.get('/').text
    with C.closing() as db:
        db.execute("UPDATE submissions SET status = 'hidden' WHERE id = ?", (sid,))
    assert client.get(f'/api/filters/{sid}/bundle').status_code == 404       # hidden filters can't be tried
    assert client.get('/api/filters/999/bundle').status_code == 404


def test_submit_left_label(env):
    client, C, M = env
    at = dt.datetime(2026, 12, 6, 15, 0, tzinfo=C.TZ)
    assert C.submit_left_label(at) == '9h'
    assert C.submit_left_label(at.replace(hour=23, minute=15)) == '45m'


def test_feed_votes(env):
    client, C, M = env
    ids = seed(C, 3)
    client.cookies.clear()
    vote = lambda sid, v: client.post('/api/upvote', json={'id': sid, 'value': v})
    assert vote(ids[0], 1).status_code == 403                                   # no voter cookie yet
    client.get('/')
    assert vote(ids[1], 1).json() == {'id': ids[1], 'score': 1, 'mine': 1}
    assert vote(ids[1], 1).json()['score'] == 1                                 # one vote per browser
    assert vote(ids[2], -1).json()['score'] == -1
    assert vote(ids[1], -1).json()['score'] == -1                               # changed its mind
    assert vote(ids[1], 0).json() == {'id': ids[1], 'score': 0, 'mine': 0}      # cleared
    assert vote(ids[0], 1).status_code == 200
    page = client.get('/').text
    assert page.index(f'id="f-{ids[0]}"') < page.index(f'id="f-{ids[1]}"') < page.index(f'id="f-{ids[2]}"')   # by score
    assert vote(ids[0], 2).status_code == 400 and vote(999, 1).status_code == 404
    old = seed(C, 1, day='2026-11-01')
    assert vote(old[0], 1).status_code == 200                                   # every day stays open for votes


def test_no_votes_on_your_own(env):
    client, C, M = env
    client.get('/')
    voter = M.voter_id(type('R', (), {'cookies': client.cookies})())
    mine = seed(C, 1, maker_voter=voter)
    assert client.post('/api/upvote', json={'id': mine[0], 'value': 1}).status_code == 403


def test_answering_a_request(env):
    client, C, M = env
    join(client, 'Ada')
    rid = client.post('/api/requests', json={'text': 'Flash on, 2003 point-and-shoot'}).json()['id']
    page = client.get('/').text
    assert f'id="r-{rid}"' in page and f'/make?request={rid}' in page and 'No takes yet' in page
    mk = client.get(f'/make?request={rid}').text
    assert "Answer A Request" in mk and "Original Filter" not in mk and f'id="request-pick" value="{rid}"' in mk
    assert client.post('/api/submissions', params={'request': 999}, content=bundle_json('X')).status_code == 404
    sid = client.post('/api/submissions', params={'request': rid}, content=bundle_json('Flashy')).json()['id']
    page = client.get('/').text
    assert f'href="#r-{rid}"' in page and f'class="rbtn hp-take" href="/#f-{sid}"' in page and f'id="f-{sid}"' in page


def test_request_votes(env):
    client, C, M = env
    rid = client.post('/api/requests', json={'text': 'Underwater disco'}).json()['id']
    vote = lambda v: client.post('/api/upvote', json={'id': rid, 'kind': 'request', 'value': v})
    assert vote(1).status_code == 403                                           # your own request
    other = type(client)(M.app)
    other.get('/')
    r = other.post('/api/upvote', json={'id': rid, 'kind': 'request', 'value': 1})
    assert r.status_code == 200 and r.json()['score'] == 1
    assert other.post('/api/upvote', json={'id': rid, 'kind': 'request', 'value': -1}).json()['score'] == -1


def test_admin_delete(env):
    client, C, M = env
    join(client, 'Ada')
    sid = client.post('/api/submissions', content=bundle_json('Gone')).json()['id']
    rid = client.post('/api/requests', json={'text': 'Something spooky'}).json()['id']
    assert client.post('/api/admin/delete', json={'kind': 'filter', 'id': sid}).status_code == 403
    assert 'class="rbtn hp-del"' not in client.get('/').text
    assert client.get('/admin').status_code == 200 and 'Sign in with Google' in client.get('/admin').text
    email = 'kgnaromin@berkeley.edu'
    client.cookies.set('admin', f'{email}.{M._sign("admin:" + email)}')
    client.cookies.set('admin', 'riya_sehgal@berkeley.edu.forged')              # a forged cookie is ignored
    assert client.post('/api/admin/delete', json={'kind': 'filter', 'id': sid}).status_code == 403
    client.cookies.set('admin', f'{email}.{M._sign("admin:" + email)}')
    assert 'class="rbtn hp-del"' in client.get('/').text
    assert client.post('/api/admin/delete', json={'kind': 'filter', 'id': sid}).status_code == 200
    assert client.post('/api/admin/delete', json={'kind': 'request', 'id': rid}).status_code == 200
    page = client.get('/').text
    assert f'id="f-{sid}"' not in page and f'id="r-{rid}"' not in page
    assert client.get(f'/api/filters/{sid}/bundle').status_code == 404


def test_post_destinations(env):
    client, C, M = env
    join(client, 'Ada')
    fotd = client.post('/api/submissions', content=bundle_json('Daily')).json()['id']
    orig = client.post('/api/submissions', params={'dest': 'original'}, content=bundle_json('Mine')).json()['id']
    assert client.post('/api/submissions', params={'dest': 'nowhere'}, content=bundle_json('X')).status_code == 400
    page = client.get('/').text
    assert f'id="f-{fotd}"' in page and f'id="f-{orig}"' in page
    post = lambda i: page[page.index(f'id="f-{i}"'):page.index(f'id="f-{i}"') + 400]
    assert 'data-dest="prompt"' in post(fotd) and 'data-dest="original"' in post(orig)
    assert 'Original Filter' in client.get('/make').text
    assert 'Answer A Request' not in client.get('/make').text                    # only from a request card
