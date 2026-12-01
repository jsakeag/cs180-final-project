"""Nightly backup (cron): the SQLite database plus every submission's bundle.json, kept 14 days."""
import datetime as dt
import sqlite3
import tarfile
import time
from pathlib import Path

DATA = Path('/var/lib/filters')
OUT = Path('/var/backups/filters')
OUT.mkdir(parents=True, exist_ok=True)
stamp = dt.date.today().isoformat()
src = sqlite3.connect(DATA / 'filters.db')
dst = sqlite3.connect(OUT / f'filters-{stamp}.db')
src.backup(dst)
dst.close()
src.close()
with tarfile.open(OUT / f'bundles-{stamp}.tar.gz', 'w:gz') as tar:
    for b in sorted((DATA / 'subs').glob('*/bundle.json')):
        tar.add(b, arcname=f'{b.parent.name}/bundle.json')
for f in OUT.iterdir():
    if f.stat().st_mtime < time.time() - 14 * 86400:
        f.unlink()
