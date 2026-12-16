"""Filter of the Day: the web app.

    cd platform && .venv/bin/uvicorn app.main:app --reload        # dev, http://127.0.0.1:8000

Pages are server-rendered (Jinja); the feed votes with a little JS against
/api/upvote. Uploads come from filters/submit.py with a Bearer
token. See PLAN.md.
"""
import base64
import datetime as dt
import hashlib
import hmac
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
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


@app.get('/studio', include_in_schema=False)
@app.get('/studio/{rest:path}', include_in_schema=False)
def studio_moved(rest: str = ''):
    """The web Filter Studio is now the editor's Colour panel: old links go there."""
    return RedirectResponse('/make', status_code=301)


@app.get('/archive', include_in_schema=False)
@app.get('/credits', include_in_schema=False)
@app.get('/join', include_in_schema=False)
@app.get('/day/{rest:path}', include_in_schema=False)
@app.get('/vote/{rest:path}', include_in_schema=False)
def page_removed(rest: str = ''):
    """The site is the feed, the editor and voting now: links to the old pages go to the feed."""
    return RedirectResponse('/', status_code=301)


@app.get('/f/{sid}', include_in_schema=False)
def filter_moved(sid: int):
    """A filter's own page is gone: land on its post in the feed."""
    return RedirectResponse(f'/#f-{sid}', status_code=301)


if os.environ.get('FILTERS_DEV') == '1':      # test pages and their photos (tests/parity.py); never in production
    app.mount('/test', StaticFiles(directory=C.HERE.parent / 'tests' / 'web'), name='test')
    app.mount('/photos', StaticFiles(directory=C.CODE / 'testphotos'), name='photos')

check_lock = threading.Lock()           # one upload check at a time (1 CPU, little RAM)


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
    """Every page gets a signed voter cookie, so a browser is known from its first visit (a maker's first post
    links them to the browser they vote from). The JSON API only accepts an existing cookie."""
    v = voter_id(request)
    request.state.voter = v or secrets.token_hex(12)
    response = await call_next(request)
    if v is None and not request.url.path.startswith(('/api/', '/static/', '/media/')):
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


def card(con, s):
    """What the pages and the vote API show for a submission. Pictures are drawn in the browser (live.js), on the
    viewer's webcam or a photo of theirs, from the filter's bundle."""
    maker = con.execute('SELECT name FROM makers WHERE id = ?', (s['maker'],)).fetchone()
    return dict(id=s['id'], title=s['title'], maker=maker['name'] if maker else '?', rating=round(s['rating']),
                games=s['games'], wins=s['wins'], placed=s['placed'], parts=s['parts'].split(','))


def leaderboard(con, day, voter=None):
    """A day's filters, best first: score (upvotes minus downvotes), then newest. Each card gets its score, its rank and
    the viewer's own vote (1, -1 or 0)."""
    rows = con.execute("""SELECT s.*, COALESCE(SUM(v.value), 0) score, COALESCE(MAX(CASE WHEN v.voter = ? THEN v.value END), 0) mine
                          FROM submissions s LEFT JOIN post_votes v ON v.submission = s.id
                          WHERE s.day = ? AND s.status = 'ready' GROUP BY s.id ORDER BY score DESC, s.created DESC, s.id DESC""",
                       (voter or '', day)).fetchall()
    asked = {r['id']: r['text'] for r in con.execute(
        'SELECT id, text FROM requests WHERE id IN (%s)' % ','.join('?' * len(rows)), [r['request'] for r in rows])} if rows else {}
    return [dict(card(con, sub_dict(r)), score=r['score'], mine=r['mine'], created=r['created'], rank=i + 1,
                 dest=r['dest'], answers=r['request'], answers_text=asked.get(r['request'])) for i, r in enumerate(rows)]


def page(request, template, **ctx):
    """Render a page. Every page gets the menu bar's facts: today's prompt, the time left, whether there's a vote."""
    today = C.today().isoformat()
    with db() as con:
        prompt = prompt_text(con, today)
        n = con.execute("SELECT COUNT(*) FROM submissions WHERE day = ? AND status = 'ready'", (today,)).fetchone()[0]
    bar = dict(prompt=prompt, time_left=C.submit_left_label())
    return templates.TemplateResponse(request, template, dict(ctx, today=today, bar=bar))


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
@app.get('/', response_class=HTMLResponse)
def home(request: Request):
    """The landing feed: every filter for today's and yesterday's prompts, today's prompt beside it, past days below."""
    today, yesterday = C.open_days()
    voter = voter_id(request)
    with db() as con:
        days, posts = [], []
        for d in (today, yesterday):                 # the sidebar's Filter of the Day
            text = prompt_text(con, d)
            if text:
                board = [c for c in leaderboard(con, d, voter) if c['dest'] == 'prompt']
                top = board[0] if board and board[0]['score'] > 0 else None
                days.append(dict(day=d, text=text, top=top, count=len(board), is_today=d == today))
        # the feed: every filter ever posted (Today / All time is picked in the page)
        for (d,) in con.execute("SELECT DISTINCT day FROM submissions WHERE status = 'ready' ORDER BY day DESC").fetchall():
            text = prompt_text(con, d) or ''
            board = leaderboard(con, d, voter)
            best = next((c for c in board if c['dest'] == 'prompt'), None)    # the day's Filter of the Day
            posts += [dict(c, day=d, is_today=d == today, prompt=text, fotd=c is best and c['score'] > 0) for c in board]
        ids = [p['id'] for p in posts]               # your own filters: no vote buttons (the server refuses them)
        subs = [dict(r) for r in con.execute(f"SELECT id, maker FROM submissions WHERE id IN ({','.join('?' * len(ids))})", ids)] if ids else []
        own = _own(con, voter, subs, maker_cookie(request)) if ids else set()
        for p in posts:
            p['own'] = p['id'] in own
        # filter requests ("Submit a request"), with their votes and the takes that answer them
        for r in con.execute("""SELECT q.id, q.text, q.name, q.voter, q.created, COALESCE(SUM(v.value), 0) score,
                                       COALESCE(MAX(CASE WHEN v.voter = ? THEN v.value END), 0) mine
                                FROM requests q LEFT JOIN request_votes v ON v.request = q.id GROUP BY q.id""", (voter or '',)).fetchall():
            day = dt.datetime.fromisoformat(r['created']).astimezone(C.TZ).date().isoformat()
            takes = [dict(id=t['id'], title=t['title'], maker=t['name'] or '?') for t in con.execute(
                "SELECT s.id, s.title, m.name FROM submissions s LEFT JOIN makers m ON m.id = s.maker "
                "WHERE s.request = ? AND s.status = 'ready' ORDER BY s.id", (r['id'],))]
            posts.append(dict(kind='request', id=r['id'], text=r['text'], maker=r['name'] or 'someone', takes=takes,
                              score=r['score'], mine=r['mine'], own=bool(voter) and r['voter'] == voter,
                              created=r['created'], is_today=day == today))
        posts.sort(key=lambda p: (p['score'], p['created']), reverse=True)
        past = []
        for r in con.execute('SELECT day, text FROM prompts WHERE day < ? ORDER BY day DESC LIMIT 3', (today,)):
            board = [c for c in leaderboard(con, r['day']) if c['dest'] == 'prompt']
            past.append(dict(day=r['day'], text=r['text'], top=board[0] if board else None))
    # Past days without a winner (or no past days yet) show the editor's sample filters instead.
    samples = [s['name'] for s in starters()]
    for i, d in enumerate(past):               # a sample named in the prompt ("1970s family photo" -> 1970s) if any
        match = [s for s in samples if s.lower() in d['text'].lower()]
        d['sample'] = None if d['top'] or not samples else (match or samples)[0 if match else i % len(samples)]
    if not past:
        past = [dict(day=None, text=s.replace('_', ' ').title(), top=None, sample=s) for s in samples[:3]]
    now = C.now()
    midnight = dt.datetime.combine(now.date() + dt.timedelta(days=1), dt.time(), tzinfo=C.TZ)
    return page(request, 'home.html', days=days, posts=posts, past=past, admin=admin_email(request),
                fotd=days[0] if days and days[0]['is_today'] else None,
                ends_in=int((midnight - now).total_seconds()), day_of_year=(now.date() - dt.date(2026, 12, 7)).days + 1)   # day 1: the project began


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


@app.get('/about', response_class=HTMLResponse)
def about(request: Request):
    """The project write-up."""
    return page(request, 'about.html')


@app.get('/make', response_class=HTMLResponse)
def make(request: Request):
    with db() as con:
        prompt = prompt_text(con, C.today().isoformat())
        mid = maker_cookie(request)
        me = con.execute('SELECT name FROM makers WHERE id = ?', (mid,)).fetchone() if mid else None
        rid = request.query_params.get('request')
        asked = con.execute('SELECT id, text FROM requests WHERE id = ?', (int(rid),)).fetchone() if rid and rid.isdigit() else None
    return page(request, 'make.html', prompt=prompt, maker=me['name'] if me else None, time_left=C.submit_left_label(),
                asked=asked)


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


@app.post('/api/upvote')
async def upvote(request: Request):
    """Up (1), down (-1) or clear (0) your vote on a filter or ({kind: 'request'}) a filter request, from the feed.
    One vote per browser per post, never on your own."""
    voter = voter_id(request)
    if voter is None:
        raise HTTPException(403, 'no voter cookie: reload the page')
    try:
        v = await request.json()
        sid, value, kind = int(v['id']), int(v['value']), v.get('kind', 'filter')
    except (ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(400, 'bad vote')
    if value not in (-1, 0, 1) or kind not in ('filter', 'request'):
        raise HTTPException(400, 'bad vote')
    ip = client_ip(request)
    if kind == 'request':
        return vote_request(voter, sid, value, ip)
    with db() as con, C.transaction(con):
        r = con.execute("SELECT * FROM submissions WHERE id = ? AND status = 'ready'", (sid,)).fetchone()
        if r is None:
            raise HTTPException(404, 'no such filter')
        if sid in _own(con, voter, [sub_dict(r)], maker_cookie(request)):
            raise HTTPException(403, "you can't vote on your own filter")
        if _too_many_votes(con, voter, ip):
            raise HTTPException(429, 'that is a lot of votes; take a break')
        if value:
            con.execute('INSERT INTO post_votes (submission, voter, value, ip, created) VALUES (?, ?, ?, ?, ?) '
                        'ON CONFLICT(submission, voter) DO UPDATE SET value = excluded.value, created = excluded.created',
                        (sid, voter, value, ip, C.stamp()))
        else:
            con.execute('DELETE FROM post_votes WHERE submission = ? AND voter = ?', (sid, voter))
        score = con.execute('SELECT COALESCE(SUM(value), 0) FROM post_votes WHERE submission = ?', (sid,)).fetchone()[0]
    return {'id': sid, 'score': score, 'mine': value}


def _too_many_votes(con, voter, ip):
    n = 0
    for t in ('post_votes', 'request_votes'):
        a, b = con.execute(f'SELECT SUM(voter = ?), SUM(ip = ?) FROM {t} WHERE created > ?',
                           (voter, ip, C.stamp_ago(3600))).fetchone()
        n = max(n, (a or 0) / C.VOTES_PER_HOUR, (b or 0) / C.VOTES_PER_HOUR_IP)
    return n >= 1


def vote_request(voter, rid, value, ip):
    with db() as con, C.transaction(con):
        r = con.execute('SELECT voter FROM requests WHERE id = ?', (rid,)).fetchone()
        if r is None:
            raise HTTPException(404, 'no such request')
        if r['voter'] and r['voter'] == voter:
            raise HTTPException(403, "you can't vote on your own request")
        if _too_many_votes(con, voter, ip):
            raise HTTPException(429, 'that is a lot of votes; take a break')
        if value:
            con.execute('INSERT INTO request_votes (request, voter, value, ip, created) VALUES (?, ?, ?, ?, ?) '
                        'ON CONFLICT(request, voter) DO UPDATE SET value = excluded.value, created = excluded.created',
                        (rid, voter, value, ip, C.stamp()))
        else:
            con.execute('DELETE FROM request_votes WHERE request = ? AND voter = ?', (rid, voter))
        score = con.execute('SELECT COALESCE(SUM(value), 0) FROM request_votes WHERE request = ?', (rid,)).fetchone()[0]
    return {'id': rid, 'score': score, 'mine': value}


# --------------------------------------------------------------------------
# Admins: Google sign-in (/admin) and deleting posts and requests
# --------------------------------------------------------------------------
def admin_email(request):
    """The signed-in admin's email from the 'admin' cookie, or None."""
    v, _, sig = request.cookies.get('admin', '').rpartition('.')
    return v if v and hmac.compare_digest(sig, _sign('admin:' + v)) and v in C.ADMIN_EMAILS else None


def _site(request):
    return f"{'https' if C.SECURE else request.url.scheme}://{request.url.netloc}"


@app.get('/admin', response_class=HTMLResponse)
def admin_page(request: Request):
    return page(request, 'admin.html', admin=admin_email(request), ready=bool(C.GOOGLE_CLIENT_ID and C.GOOGLE_CLIENT_SECRET),
                error=request.query_params.get('error'))


@app.get('/admin/login', include_in_schema=False)
def admin_login(request: Request):
    if not (C.GOOGLE_CLIENT_ID and C.GOOGLE_CLIENT_SECRET):
        return RedirectResponse('/admin?error=setup', status_code=303)
    import urllib.parse
    state = secrets.token_urlsafe(16)
    q = urllib.parse.urlencode(dict(client_id=C.GOOGLE_CLIENT_ID, redirect_uri=_site(request) + '/admin/google',
                                    response_type='code', scope='openid email', state=state, prompt='select_account'))
    r = RedirectResponse('https://accounts.google.com/o/oauth2/v2/auth?' + q, status_code=303)
    r.set_cookie('admin_state', state, max_age=600, httponly=True, samesite='lax', secure=C.SECURE)
    return r


@app.get('/admin/google', include_in_schema=False)
def admin_google(request: Request):
    """Google sends the admin back here: trade the code for their verified email (straight from Google over TLS)."""
    import urllib.parse, urllib.request
    code, state = request.query_params.get('code'), request.query_params.get('state', '')
    if not code or not state or not hmac.compare_digest(state, request.cookies.get('admin_state', '')):
        return RedirectResponse('/admin?error=failed', status_code=303)
    body = urllib.parse.urlencode(dict(code=code, client_id=C.GOOGLE_CLIENT_ID, client_secret=C.GOOGLE_CLIENT_SECRET,
                                       redirect_uri=_site(request) + '/admin/google', grant_type='authorization_code')).encode()
    try:
        with urllib.request.urlopen('https://oauth2.googleapis.com/token', body, timeout=10) as resp:
            id_token = json.load(resp)['id_token']
        payload = id_token.split('.')[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))
    except Exception:
        return RedirectResponse('/admin?error=failed', status_code=303)
    email = (claims.get('email') or '').lower()
    if claims.get('aud') != C.GOOGLE_CLIENT_ID or not claims.get('email_verified') or email not in C.ADMIN_EMAILS:
        return RedirectResponse('/admin?error=notadmin', status_code=303)
    r = RedirectResponse('/', status_code=303)
    r.set_cookie('admin', f'{email}.{_sign("admin:" + email)}', max_age=30 * 86400, httponly=True,
                 samesite='lax', secure=C.SECURE)
    r.delete_cookie('admin_state')
    return r


@app.post('/admin/logout', include_in_schema=False)
def admin_logout():
    r = RedirectResponse('/admin', status_code=303)
    r.delete_cookie('admin')
    return r


@app.post('/api/admin/delete')
async def admin_delete(request: Request):
    """Delete a filter (hidden: status 'deleted', its files kept) or a request (removed), for admins."""
    if not admin_email(request):
        raise HTTPException(403, 'admins only: sign in at /admin')
    try:
        v = await request.json()
        kind, i = v['kind'], int(v['id'])
    except (ValueError, KeyError, TypeError):
        raise HTTPException(400, 'bad request')
    with db() as con, C.transaction(con):
        if kind == 'filter':
            n = con.execute("UPDATE submissions SET status = 'deleted' WHERE id = ?", (i,)).rowcount
        elif kind == 'request':
            con.execute('DELETE FROM request_votes WHERE request = ?', (i,))
            con.execute('UPDATE submissions SET request = NULL WHERE request = ?', (i,))
            n = con.execute('DELETE FROM requests WHERE id = ?', (i,)).rowcount
        else:
            raise HTTPException(400, 'bad request')
    if not n:
        raise HTTPException(404, 'not found')
    return {'deleted': kind, 'id': i}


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


def _limit_memory():
    try:
        import resource
        gb = 1 << 30
        resource.setrlimit(resource.RLIMIT_AS, (int(1.5 * gb), int(1.5 * gb)))
    except (ImportError, ValueError, OSError):
        pass                                    # macOS can't limit address space; fine for development


def prepare(raw):
    """Check an upload in a subprocess (bundle.py check: validate, clean) -> (temp dir with bundle.json, meta).
    Nothing is rendered on the server: pages draw filters in the browser. Raises HTTPException."""
    tmp = Path(tempfile.mkdtemp(dir=C.DATA, prefix='upload-'))
    (tmp / 'upload.json').write_bytes(raw)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    try:
        with check_lock:
            p = subprocess.run([sys.executable, str(C.CODE / 'bundle.py'), 'check', str(tmp / 'upload.json'),
                                str(tmp / 'out')], cwd=C.CODE, env=env, capture_output=True, text=True,
                               timeout=60, preexec_fn=_limit_memory if os.name == 'posix' else None)
    except subprocess.TimeoutExpired:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(422, 'checking the filter took too long')
    if p.returncode == 2:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(422, p.stderr.strip().splitlines()[-1] if p.stderr.strip() else 'invalid bundle')
    if p.returncode != 0:
        shutil.rmtree(tmp, ignore_errors=True)
        print(p.stderr, file=sys.stderr)
        raise HTTPException(500, 'checking the filter failed (the server log has details)')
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
    answers = request.query_params.get('request')     # answering a filter request from the feed
    answers = int(answers) if answers and answers.isdigit() else None
    # where it goes in the feed: today's prompt (FOTD, the default), an original filter, or an answer to a request
    dest = 'request' if answers is not None else request.query_params.get('dest') or 'prompt'
    if dest not in ('prompt', 'original', 'request') or (dest == 'request' and answers is None):
        raise HTTPException(400, 'post to the prompt, as an original filter, or to a request')
    if answers is not None:
        with db() as con:
            if con.execute('SELECT 1 FROM requests WHERE id = ?', (answers,)).fetchone() is None:
                raise HTTPException(404, 'that request is gone')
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
            cur = con.execute('INSERT INTO submissions (maker, day, title, parts, uses_face, created, ip, request, dest) '
                              'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', (maker_id, day, meta['title'], ','.join(meta['parts']),
                                                                 int(meta['uses_face']), C.stamp(), ip, answers, dest))
            sid = cur.lastrowid
            subs = ready_subs(con, day)
            s = next(x for x in subs if x['id'] == sid)
            R.start_placement(s, subs)
            con.execute('UPDATE submissions SET rating=?, placed=?, above=?, below=? WHERE id=?',
                        (s['rating'], int(s['placed']), s['above'], s['below'], sid))
            shutil.move(str(tmp / 'out'), C.SUBS / str(sid))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    body = {'id': sid, 'day': day, 'url': f'{str(request.base_url).rstrip("/")}/#f-{sid}'}
    if token is None:
        return body
    resp = JSONResponse(dict(body, name=new_name, token=token))   # signed in from now on, in this browser
    sign_in(resp, maker_id)
    return resp


@app.post('/api/requests')
async def filter_request(request: Request):
    """Ask for a filter ("2003 point-and-shoot with the flash on"). Stored for the prompt queue: admin `requests`."""
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(422, 'send JSON: {"text": ..., "name": ...}')
    if not isinstance(body, dict):
        raise HTTPException(422, 'send JSON: {"text": ..., "name": ...}')
    text = ' '.join(str(body.get('text') or '').split())
    name = clean_name(str(body.get('name') or ''))
    if not 3 <= len(text) <= C.REQUEST_MAX:
        raise HTTPException(422, f'describe the filter in 3 to {C.REQUEST_MAX} characters')
    ip = client_ip(request)
    with db() as con, C.transaction(con):
        n = con.execute('SELECT COUNT(*) FROM requests WHERE ip = ? AND created > ?', (ip, C.stamp_ago(3600))).fetchone()[0]
        if n >= C.REQUESTS_PER_HOUR_IP:
            raise HTTPException(429, 'that is a lot of requests: try again in an hour')
        cur = con.execute('INSERT INTO requests (text, name, voter, ip, created) VALUES (?, ?, ?, ?, ?)',
                          (text, name, voter_id(request), ip, C.stamp()))
    return {'ok': True, 'id': cur.lastrowid}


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
