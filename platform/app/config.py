"""Settings (environment variables), the database and the clock."""
import datetime as dt
import os
import secrets
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).parent
DATA = Path(os.environ.get('FILTERS_DATA', HERE.parent / 'data'))          # db + submissions
CODE = Path(os.environ.get('FILTERS_CODE', HERE.parents[1] / 'filters'))   # the filters/ package
SECURE = os.environ.get('FILTERS_SECURE') == '1'                           # https only cookies
SECRET = os.environ.get('FILTERS_SECRET', '')
if not SECRET:
    SECRET = secrets.token_hex(32)
    print('FILTERS_SECRET not set: using a random one (voter cookies reset on restart)', file=sys.stderr)
TZ = ZoneInfo('America/Los_Angeles')
SUBS = DATA / 'subs'                    # subs/<id>/: bundle.json, meta.json (filters are drawn in the browser)

MAX_UPLOAD = 2_000_000
PER_MAKER_PER_DAY = 0           # filters per name per day; 0 = unlimited
PER_IP_PER_DAY = 0              # filters from one address per day; 0 = unlimited
NEW_NAMES_PER_IP_PER_DAY = 5
VOTES_PER_HOUR = 300
VOTES_PER_HOUR_IP = 600
REQUESTS_PER_HOUR_IP = 10       # filter requests from one address per hour
REQUEST_MAX = 280               # characters in a filter request

# Admins sign in with Google (/admin) and can delete any post or request. The OAuth client comes from the
# environment (/etc/filters.env on the server); its redirect URI is <SITE>/admin/google.
ADMIN_EMAILS = {e.strip().lower() for e in os.environ.get(
    'FILTERS_ADMINS', 'riya_sehgal@berkeley.edu,kgnaromin@berkeley.edu').split(',') if e.strip()}
GOOGLE_CLIENT_ID = os.environ.get('GOOGLE_CLIENT_ID', '')
GOOGLE_CLIENT_SECRET = os.environ.get('GOOGLE_CLIENT_SECRET', '')


def now():
    return dt.datetime.now(TZ)


def today():
    return now().date()


def open_days():
    """Days you can vote on: today and yesterday (submit on day D, vote on D and D+1)."""
    t = today()
    return [t.isoformat(), (t - dt.timedelta(days=1)).isoformat()]


def closes_at(day):
    """When voting on `day` ends (midnight at the end of the next day, Pacific)."""
    d = dt.date.fromisoformat(day) + dt.timedelta(days=2)
    return dt.datetime(d.year, d.month, d.day, tzinfo=TZ)


def submit_left_label(at=None):
    """'9h' / '45m': how long until today's prompt stops taking filters (midnight Pacific), for the editor."""
    at = at or now()
    d = at.date() + dt.timedelta(days=1)
    mins = max(0, int((dt.datetime(d.year, d.month, d.day, tzinfo=TZ) - at).total_seconds() // 60))
    return f'{mins // 60}h' if mins >= 60 else f'{mins}m'


def closes_label(day):
    """'Wed midnight': the end of voting on `day`, for pages."""
    return (closes_at(day) - dt.timedelta(minutes=1)).strftime('%a') + ' midnight'


def stamp_ago(seconds):
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=seconds)).isoformat(timespec='seconds')


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def connect():
    DATA.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DATA / 'filters.db', timeout=10, isolation_level=None)   # autocommit; explicit BEGIN
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA foreign_keys=ON')
    return db


def init():
    with closing() as db:
        db.executescript((HERE / 'schema.sql').read_text())
        for table in ('makers', 'submissions'):         # added after launch: ALTER existing databases
            if 'ip' not in {r['name'] for r in db.execute(f'PRAGMA table_info({table})')}:
                db.execute(f"ALTER TABLE {table} ADD COLUMN ip TEXT NOT NULL DEFAULT ''")
        if 'request' not in {r['name'] for r in db.execute('PRAGMA table_info(submissions)')}:
            db.execute('ALTER TABLE submissions ADD COLUMN request INTEGER')   # the filter request it answers
        if 'dest' not in {r['name'] for r in db.execute('PRAGMA table_info(submissions)')}:
            db.execute("ALTER TABLE submissions ADD COLUMN dest TEXT NOT NULL DEFAULT 'prompt'")   # where it was posted
            db.execute("UPDATE submissions SET dest = 'request' WHERE request IS NOT NULL")


@contextmanager
def closing():
    db = connect()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def transaction(db):
    """BEGIN IMMEDIATE: one writer at a time, so read-modify-write (votes) can't interleave."""
    db.execute('BEGIN IMMEDIATE')
    try:
        yield db
        db.execute('COMMIT')
    except BaseException:
        db.execute('ROLLBACK')
        raise
