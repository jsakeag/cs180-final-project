"""Filter of the Day: the web app.

    cd platform && .venv/bin/uvicorn app.main:app --reload        # dev, http://127.0.0.1:8000

Pages are server-rendered (Jinja); the vote page uses a little JS against
/api/matchup and /api/vote. Uploads come from filters/submit.py with a Bearer
token. See PLAN.md.
"""
import base64
import hashlib
import hmac
import json
import os
import random
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import config as C
from . import ranking as R

@asynccontextmanager
async def lifespan(_):
    C.init()
    yield


app = FastAPI(title='Filter of the Day', docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
templates = Jinja2Templates(directory=C.HERE / 'templates')
app.mount('/static', StaticFiles(directory=C.HERE / 'static'), name='static')
# In production Caddy serves these two directly; these mounts are for development.
C.SUBS.mkdir(parents=True, exist_ok=True)
app.mount('/media', StaticFiles(directory=C.SUBS), name='media')
app.mount('/photos', StaticFiles(directory=C.PHOTOS), name='photos')


@app.get('/studio', include_in_schema=False)
@app.get('/studio/{rest:path}', include_in_schema=False)
def studio_moved(rest: str = ''):
    """The web Filter Studio is now the editor's Colour panel: old links go there."""
    return RedirectResponse('/make', status_code=301)


if os.environ.get('FILTERS_DEV') == '1':      # test pages (tests/parity.py); never in production
    app.mount('/test', StaticFiles(directory=C.HERE.parent / 'tests' / 'web'), name='test')

render_lock = threading.Lock()          # one render at a time (1 CPU, little RAM)
join_attempts = defaultdict(deque)      # ip -> recent /join attempts


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def db():
    return C.closing()


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def _sign(v):
    return hmac.new(C.SECRET.encode(), v.encode(), hashlib.sha256).hexdigest()[:20]


def maker_cookie(request):
    """The signed-in maker's id from the 'maker' cookie, or None."""
    raw = request.cookies.get('maker', '')
    v, _, sig = raw.partition('.')
    return int(v) if v.isdigit() and hmac.compare_digest(sig, _sign('maker:' + v)) else None


def sign_in(response, maker_id):
    v = str(maker_id)
    response.set_cookie('maker', f'{v}.{_sign("maker:" + v)}', max_age=365 * 86400, httponly=True,
                        samesite='lax', secure=C.SECURE)


def voter_id(request):
    """The voter id from the signed cookie, or None."""
    raw = request.cookies.get('voter', '')
    v, _, sig = raw.partition('.')
    return v if v and hmac.compare_digest(sig, _sign(v)) else None


@app.middleware('http')
async def voter_cookie(request: Request, call_next):
    """Every page gets a signed voter cookie, so a browser is known from its first visit (including /join,
    which links a maker to the browser they vote from). The JSON API only accepts an existing cookie."""
    v = voter_id(request)
    request.state.voter = v or secrets.token_hex(12)
    response = await call_next(request)
    if v is None and not request.url.path.startswith(('/api/', '/static/', '/media/', '/photos/')):
        response.set_cookie('voter', f'{request.state.voter}.{_sign(request.state.voter)}', max_age=365 * 86400,
                            httponly=True, samesite='lax', secure=C.SECURE)
    if request.url.path.startswith('/static/'):
        # The editor's scripts and CSS change with every deploy and have no version in their URLs: browsers must
        # check (a cheap 304 when unchanged), or they mix a new page with an old make.js.
        response.headers['Cache-Control'] = 'no-cache'
    return response


def client_ip(request):
    return request.client.host if request.client else '?'


def sub_dict(row):
    d = dict(row)
    d['placed'] = bool(d['placed'])
    return d


def ready_subs(con, day):
    return [sub_dict(r) for r in con.execute(
        "SELECT * FROM submissions WHERE day = ? AND status = 'ready' ORDER BY id", (day,))]


def prompt_text(con, day):
    r = con.execute('SELECT text FROM prompts WHERE day = ?', (day,)).fetchone()
    return r['text'] if r else None


def card(con, s, photo=None):
    """What the pages and the vote API show for a submission."""
    maker = con.execute('SELECT name FROM makers WHERE id = ?', (s['maker'],)).fetchone()
    photo = photo or (C.PORTRAITS[0] if s['uses_face'] else C.PHOTO_NAMES[0] if 'parrots' not in C.PHOTO_NAMES else 'parrots')
    return dict(id=s['id'], title=s['title'], maker=maker['name'] if maker else '?', rating=round(s['rating']),
                games=s['games'], wins=s['wins'], placed=s['placed'], parts=s['parts'].split(','),
                img=f'/media/{s["id"]}/{photo}.jpg', thumb=f'/media/{s["id"]}/{photo}_thumb.jpg')


def leaderboard(con, day):
    subs = ready_subs(con, day)
    ranked = R.ranking(subs)
    placing = [s for s in subs if not s['placed']]
    return [card(con, s) for s in ranked], [card(con, s) for s in placing]


def page(request, template, **ctx):
    return templates.TemplateResponse(request, template, dict(ctx, today=C.today().isoformat()))


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
@app.get('/', response_class=HTMLResponse)
def home(request: Request):
    today, yesterday = C.open_days()
    with db() as con:
        days = []
        for d in (today, yesterday):
            text = prompt_text(con, d)
            if text:
                ranked, placing = leaderboard(con, d)
                days.append(dict(day=d, text=text, ranked=ranked[:5], count=len(ranked) + len(placing),
                                 closes=C.closes_label(d), is_today=d == today))
    return page(request, 'home.html', days=days)


@app.get('/vote/{day}', response_class=HTMLResponse)
def vote_page(request: Request, day: str):
    if day not in C.open_days():
        return RedirectResponse(f'/day/{day}', status_code=303)
    with db() as con:
        text = prompt_text(con, day)
    if text is None:
        raise HTTPException(404, 'no prompt that day')
    return page(request, 'vote.html', day=day, text=text, closes=C.closes_label(day))


@app.get('/day/{day}', response_class=HTMLResponse)
def day_page(request: Request, day: str):
    with db() as con:
        text = prompt_text(con, day)
        if text is None:
            raise HTTPException(404, 'no prompt that day')
        ranked, placing = leaderboard(con, day)
    return page(request, 'day.html', day=day, text=text, ranked=ranked, placing=placing,
                open=day in C.open_days(), closes=C.closes_label(day))


@app.get('/f/{sid}', response_class=HTMLResponse)
def filter_page(request: Request, sid: int):
    with db() as con:
        r = con.execute("SELECT * FROM submissions WHERE id = ? AND status = 'ready'", (sid,)).fetchone()
        if r is None:
            raise HTTPException(404, 'no such filter')
        s = sub_dict(r)
        c = card(con, s)
        text = prompt_text(con, s['day'])
        rank = [x['id'] for x in R.ranking(ready_subs(con, s['day']))]
    photos = [dict(name=p, img=f'/media/{sid}/{p}.jpg', thumb=f'/media/{sid}/{p}_thumb.jpg', original=f'/photos/{p}.jpg')
              for p in C.PHOTO_NAMES if (C.SUBS / str(sid) / f'{p}_thumb.jpg').exists()]
    if s['uses_face']:                                  # face filters first: that's where they show
        photos.sort(key=lambda p: p['name'] not in C.PORTRAITS)
    return page(request, 'filter.html', s=c, day=s['day'], text=text, photos=photos,
                rank=rank.index(sid) + 1 if sid in rank else None, of=len(rank),
                lut=(C.SUBS / str(sid) / 'look.cube').exists())


@app.get('/credits', response_class=HTMLResponse)
def credits(request: Request):
    return page(request, 'credits.html', photos=C.PHOTO_LIST)


@app.get('/about', response_class=HTMLResponse)
def about(request: Request):
    return page(request, 'about.html')


@app.get('/archive', response_class=HTMLResponse)
def archive(request: Request):
    with db() as con:
        rows = con.execute('SELECT day, text FROM prompts WHERE day <= ? ORDER BY day DESC',
                           (C.today().isoformat(),)).fetchall()
        days = []
        for r in rows:
            ranked, placing = leaderboard(con, r['day'])
            days.append(dict(day=r['day'], text=r['text'], winner=ranked[0] if ranked else None,
                             count=len(ranked) + len(placing), open=r['day'] in C.open_days()))
    return page(request, 'archive.html', days=days)


@app.get('/join', response_class=HTMLResponse)
def join_form(request: Request):
    return page(request, 'join.html', token=None, error=None)


def clean_name(name):
    return ' '.join((name or '').split())[:30]


def check_new_name(con, name, ip):
    """Raise HTTPException unless `name` can be taken by a new maker from this address."""
    if len(name) < 2:
        raise HTTPException(422, 'pick a display name (2 to 30 characters)')
    if con.execute('SELECT 1 FROM makers WHERE name = ?', (name,)).fetchone():
        raise HTTPException(409, 'that name is taken: pick another (or sign in with your token)')
    n = con.execute("SELECT COUNT(*) FROM makers WHERE ip = ? AND created > ?",
                    (ip, C.stamp_ago(86400))).fetchone()[0]
    if n >= C.NEW_NAMES_PER_IP_PER_DAY:
        raise HTTPException(429, 'too many new names from here today')


def create_maker(con, name, request):
    """-> (id, token). Call inside a transaction, after check_new_name."""
    token = secrets.token_urlsafe(24)
    cur = con.execute("INSERT INTO makers (name, token_hash, invite, voter, created, ip) VALUES (?, ?, '', ?, ?, ?)",
                      (name, token_hash(token), request.state.voter, C.stamp(), client_ip(request)))
    return cur.lastrowid, token


@app.post('/join', response_class=HTMLResponse)
def join(request: Request, name: str = Form(...)):
    """Pick a name and get an upload token (for submit.py or another device). The editor doesn't need this:
    submitting there with a name does the same."""
    if _throttled(request):
        return page(request, 'join.html', token=None, error='Too many tries; wait an hour.')
    name = clean_name(name)
    try:
        with db() as con, C.transaction(con):
            check_new_name(con, name, client_ip(request))
            maker_id, token = create_maker(con, name, request)
    except HTTPException as e:
        return page(request, 'join.html', token=None, error=e.detail[0].upper() + e.detail[1:] + '.')
    resp = page(request, 'join.html', token=token, name=name, error=None,
                server=str(request.base_url).rstrip('/'))
    sign_in(resp, maker_id)
    return resp


def _throttled(request):
    q = join_attempts[client_ip(request)]
    while q and q[0] < time.time() - 3600:
        q.popleft()
    q.append(time.time())
    return len(q) > 10


@app.get('/login', response_class=HTMLResponse)
def login_form(request: Request):
    return page(request, 'login.html', error=None)


@app.post('/login', response_class=HTMLResponse)
def login(request: Request, token: str = Form(...)):
    if _throttled(request):
        return page(request, 'login.html', error='Too many tries; wait an hour.')
    with db() as con:
        r = con.execute('SELECT id FROM makers WHERE token_hash = ?', (token_hash(token.strip()),)).fetchone()
    if r is None:
        return page(request, 'login.html', error="That token doesn't match anyone.")
    resp = RedirectResponse('/make', status_code=303)
    sign_in(resp, r['id'])
    return resp


@app.get('/make', response_class=HTMLResponse)
def make(request: Request):
    with db() as con:
        prompt = prompt_text(con, C.today().isoformat())
        mid = maker_cookie(request)
        me = con.execute('SELECT name FROM makers WHERE id = ?', (mid,)).fetchone() if mid else None
    return page(request, 'make.html', prompt=prompt, maker=me['name'] if me else None, photo_count=len(C.PHOTO_NAMES))


@app.get('/api/looks')
def looks():
    """The CS180 colour looks (filters/looks/) for the editor's Colour panel, without the reference photo's path."""
    out = []
    for p in sorted((C.CODE / 'looks').glob('*.json')):
        try:
            f = json.loads(p.read_text())
        except ValueError:
            continue
        if f.get('format') == 'photofilter-1':
            f.pop('source', None)
            f['name'] = f.get('name') or p.stem
            out.append(f)
    return out


@app.get('/api/starters')
def starters():
    """Starter effect stacks for the editor. Face paint textures are embedded (`_b64`); stacks with texture
    files (image layers) aren't offered."""
    out = []
    for p in sorted((C.CODE / 'stacks').glob('*.json')):
        try:
            st = json.loads(p.read_text())
        except ValueError:
            continue
        layers = []
        for L in st.get('layers', []):
            if L.get('type') == 'image':
                break
            if L.get('type') == 'paint':
                png = C.CODE / L.get('path', '')
                if not png.is_file() or C.CODE.resolve() not in png.resolve().parents:
                    break
                L = {k: v for k, v in L.items() if k != 'path'}
                L['_b64'] = base64.b64encode(png.read_bytes()).decode()
            layers.append(L)
        else:
            if layers:
                out.append({'name': st.get('name', p.stem), 'layers': layers})
    return out


# --------------------------------------------------------------------------
# Voting API
# --------------------------------------------------------------------------
def _own(con, voter, subs, maker_id=None):
    makers = {r['id'] for r in con.execute('SELECT id FROM makers WHERE voter = ?', (voter,))} | {maker_id}
    return {s['id'] for s in subs if s['maker'] in makers}


def _seen(con, voter, day):
    return {frozenset((r['a'], r['b'])) for r in con.execute(
        'SELECT a, b FROM votes WHERE voter = ? AND day = ?', (voter, day))}


@app.get('/api/matchup')
def matchup(request: Request, day: str):
    voter = voter_id(request)
    if voter is None:
        raise HTTPException(403, 'no voter cookie: reload the page')
    if day not in C.open_days():
        raise HTTPException(409, 'voting on that day is closed')
    with db() as con:
        subs = ready_subs(con, day)
        pair = R.pick_matchup(subs, _seen(con, voter, day), _own(con, voter, subs, maker_cookie(request)))
        if pair is None:
            body = dict(done=True, count=len(subs))
        else:
            a, b = pair
            both = [p for p in (C.PORTRAITS if a['uses_face'] or b['uses_face'] else C.PHOTO_NAMES)
                    if (C.SUBS / str(a['id']) / f'{p}.jpg').exists() and (C.SUBS / str(b['id']) / f'{p}.jpg').exists()]
            photo = random.choice(both or C.PHOTO_NAMES[:1])
            body = dict(done=False, photo=photo, original=f'/photos/{photo}.jpg',
                        a=card(con, a, photo), b=card(con, b, photo))
    return body


@app.post('/api/vote')
async def vote(request: Request):
    voter = voter_id(request)
    if voter is None:
        raise HTTPException(403, 'no voter cookie: reload the page')
    try:
        v = await request.json()
        day, a, b, winner, photo = v['day'], int(v['a']), int(v['b']), v.get('winner'), v['photo']
        winner = None if winner is None else int(winner)
    except (ValueError, KeyError, TypeError):
        raise HTTPException(400, 'bad vote')
    if day not in C.open_days():
        raise HTTPException(409, 'voting on that day is closed')
    if a == b or winner not in (a, b, None) or photo not in C.PHOTO_NAMES:
        raise HTTPException(400, 'bad vote')
    ip = client_ip(request)
    with db() as con, C.transaction(con):
        n_voter, n_ip = con.execute(
            "SELECT SUM(voter = ?), SUM(ip = ?) FROM votes WHERE created > datetime('now', '-1 hour')",
            (voter, ip)).fetchone()
        if (n_voter or 0) >= C.VOTES_PER_HOUR or (n_ip or 0) >= C.VOTES_PER_HOUR_IP:
            raise HTTPException(429, 'that is a lot of votes; take a break')
        subs = ready_subs(con, day)
        by_id = {s['id']: s for s in subs}
        if a not in by_id or b not in by_id:
            raise HTTPException(400, 'those filters are not in this day')
        if {a, b} & _own(con, voter, subs, maker_cookie(request)):
            raise HTTPException(403, "you can't vote on your own filter")
        if frozenset((a, b)) in _seen(con, voter, day):
            raise HTTPException(409, 'already voted on this pair')
        before = {k: dict(s) for k, s in by_id.items()}
        R.record(by_id[a], by_id[b], winner, subs)
        for s in subs:
            if s != before[s['id']]:
                con.execute('UPDATE submissions SET rating=?, games=?, wins=?, placed=?, above=?, below=? '
                            'WHERE id=?', (s['rating'], s['games'], s['wins'], int(s['placed']),
                                           s['above'], s['below'], s['id']))
        con.execute("INSERT INTO votes (day, voter, ip, a, b, winner, photo, created) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))", (day, voter, ip, a, b, winner, photo))
    return {'ok': True}


# --------------------------------------------------------------------------
# Upload API (filters/submit.py)
# --------------------------------------------------------------------------
def maker_from(request, con, required=True):
    """The uploading maker: a Bearer token (submit.py) or the signed-in cookie (the web editor)."""
    auth = request.headers.get('authorization', '')
    if not auth.lower().startswith('bearer '):
        mid = maker_cookie(request)
        r = con.execute('SELECT * FROM makers WHERE id = ?', (mid,)).fetchone() if mid else None
        if r is None and required:
            raise HTTPException(401, 'not signed in')
        return r
    r = con.execute('SELECT * FROM makers WHERE token_hash = ?', (token_hash(auth[7:].strip()),)).fetchone()
    if r is None:
        raise HTTPException(401, 'unknown upload token')
    return r


@app.get('/api/prompt/today')
def api_prompt(request: Request):
    day = C.today().isoformat()
    with db() as con:
        text = prompt_text(con, day)
        me = maker_from(request, con) if request.headers.get('authorization') else None
    return {'day': day, 'text': text, 'maker': me['name'] if me else None}


def _limit_rendering():
    try:
        import resource
        gb = 1 << 30
        resource.setrlimit(resource.RLIMIT_AS, (int(1.5 * gb), int(1.5 * gb)))
    except (ImportError, ValueError, OSError):
        pass                                    # macOS can't limit address space; fine for development


def prepare(raw):
    """Validate + render an upload in a subprocess -> (temp dir with the results, meta). Raises HTTPException."""
    tmp = Path(tempfile.mkdtemp(dir=C.DATA, prefix='upload-'))
    (tmp / 'upload.json').write_bytes(raw)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    try:
        with render_lock:
            p = subprocess.run([sys.executable, str(C.CODE / 'bundle.py'), 'prepare', str(tmp / 'upload.json'),
                                str(tmp / 'out')], cwd=C.CODE, env=env, capture_output=True, text=True,
                               timeout=180, preexec_fn=_limit_rendering if os.name == 'posix' else None)
    except subprocess.TimeoutExpired:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(422, 'rendering took too long')
    if p.returncode == 2:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(422, p.stderr.strip().splitlines()[-1] if p.stderr.strip() else 'invalid bundle')
    if p.returncode != 0:
        shutil.rmtree(tmp, ignore_errors=True)
        print(p.stderr, file=sys.stderr)
        raise HTTPException(500, 'rendering failed (the server log has details)')
    return tmp, json.loads((tmp / 'out' / 'meta.json').read_text())


@app.post('/api/submissions')
async def upload(request: Request):
    if int(request.headers.get('content-length') or 0) > C.MAX_UPLOAD:
        raise HTTPException(413, 'bundle too large (2 MB max)')
    raw = await request.body()
    if len(raw) > C.MAX_UPLOAD:
        raise HTTPException(413, 'bundle too large (2 MB max)')
    day = C.today().isoformat()
    ip = client_ip(request)
    new_name = None                       # no sign-in: the editor sends ?name= and the first upload creates it
    with db() as con:
        maker = maker_from(request, con, required=False)
        if maker is None:
            new_name = clean_name(request.query_params.get('name'))
            if not new_name:
                raise HTTPException(401, 'add your name to submit')
            check_new_name(con, new_name, ip)
        if prompt_text(con, day) is None:
            raise HTTPException(409, 'no prompt today')
        if maker is not None:
            n = con.execute('SELECT COUNT(*) FROM submissions WHERE maker = ? AND day = ?',
                            (maker['id'], day)).fetchone()[0]
            if C.PER_MAKER_PER_DAY and n >= C.PER_MAKER_PER_DAY:
                raise HTTPException(429, f'at most {C.PER_MAKER_PER_DAY} filters per day')
        n = con.execute('SELECT COUNT(*) FROM submissions WHERE ip = ? AND day = ?', (ip, day)).fetchone()[0]
        if C.PER_IP_PER_DAY and n >= C.PER_IP_PER_DAY:
            raise HTTPException(429, f'at most {C.PER_IP_PER_DAY} filters per day from one place')
    import anyio
    tmp, meta = await anyio.to_thread.run_sync(prepare, raw)
    token = None
    try:
        with db() as con, C.transaction(con):
            if maker is None:
                check_new_name(con, new_name, ip)              # again: someone may have taken it meanwhile
                maker_id, token = create_maker(con, new_name, request)
            else:
                maker_id = maker['id']
            cur = con.execute('INSERT INTO submissions (maker, day, title, parts, uses_face, created, ip) '
                              'VALUES (?, ?, ?, ?, ?, ?, ?)', (maker_id, day, meta['title'], ','.join(meta['parts']),
                                                              int(meta['uses_face']), C.stamp(), ip))
            sid = cur.lastrowid
            subs = ready_subs(con, day)
            s = next(x for x in subs if x['id'] == sid)
            R.start_placement(s, subs)
            con.execute('UPDATE submissions SET rating=?, placed=?, above=?, below=? WHERE id=?',
                        (s['rating'], int(s['placed']), s['above'], s['below'], sid))
            shutil.move(str(tmp / 'out'), C.SUBS / str(sid))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    body = {'id': sid, 'day': day, 'url': f'{str(request.base_url).rstrip("/")}/f/{sid}'}
    if token is None:
        return body
    resp = JSONResponse(dict(body, name=new_name, token=token))   # signed in from now on, in this browser
    sign_in(resp, maker_id)
    return resp


@app.get('/api/filters/{sid}/bundle')
def filter_bundle(sid: int):
    """A submitted filter's bundle, for "Try it" in the editor (hidden filters are not served)."""
    with db() as con:
        r = con.execute("SELECT s.id, m.name FROM submissions s JOIN makers m ON m.id = s.maker "
                        "WHERE s.id = ? AND s.status = 'ready'", (sid,)).fetchone()
    f = C.SUBS / str(sid) / 'bundle.json'
    if r is None or not f.exists():
        raise HTTPException(404, 'no such filter')
    return {'maker': r['name'], 'bundle': json.loads(f.read_text())}


@app.get('/healthz')
def healthz():
    with db() as con:
        con.execute('SELECT 1')
    return {'ok': True}
