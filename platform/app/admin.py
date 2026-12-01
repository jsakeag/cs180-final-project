"""Admin CLI (run on the server, as the app user, from platform/):

    python -m app.admin prompt add 2026-12-05 "Golden hour"
    python -m app.admin prompt queue prompts.txt      # one per line, filling the next days without a prompt
    python -m app.admin prompt list
    python -m app.admin invite new --uses 40 --note "CS180 section 101"
    python -m app.admin invite list
    python -m app.admin makers
    python -m app.admin hide 12                       # take a submission down (and: unhide 12)
"""
import argparse
import datetime as dt
import secrets
import sqlite3

from . import config as C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('prompt')
    psp = p.add_subparsers(dest='sub', required=True)
    a = psp.add_parser('add')
    a.add_argument('day')
    a.add_argument('text')
    q = psp.add_parser('queue')
    q.add_argument('file')
    psp.add_parser('list')
    i = sp.add_parser('invite')
    isp = i.add_subparsers(dest='sub', required=True)
    n = isp.add_parser('new')
    n.add_argument('--uses', type=int, default=50)
    n.add_argument('--note', default='')
    n.add_argument('--code', help='choose the code (default: random)')
    isp.add_parser('list')
    sp.add_parser('makers')
    for name in ('hide', 'unhide'):
        h = sp.add_parser(name)
        h.add_argument('id', type=int)
    args = ap.parse_args()

    C.init()
    with C.closing() as db:
        if args.cmd == 'prompt' and args.sub == 'add':
            day = dt.date.fromisoformat(args.day).isoformat()
            db.execute('INSERT INTO prompts (day, text) VALUES (?, ?) ON CONFLICT(day) DO UPDATE SET text = excluded.text',
                       (day, args.text.strip()))
            print(f'{day}: {args.text.strip()}')
        elif args.cmd == 'prompt' and args.sub == 'queue':
            texts = [t.strip() for t in open(args.file) if t.strip()]
            day = C.today()
            for t in texts:
                while db.execute('SELECT 1 FROM prompts WHERE day = ?', (day.isoformat(),)).fetchone():
                    day += dt.timedelta(days=1)
                db.execute('INSERT INTO prompts (day, text) VALUES (?, ?)', (day.isoformat(), t))
                print(f'{day}: {t}')
        elif args.cmd == 'prompt':
            for r in db.execute('SELECT p.day, p.text, COUNT(s.id) n FROM prompts p LEFT JOIN submissions s '
                                'ON s.day = p.day GROUP BY p.day ORDER BY p.day'):
                mark = '  <- today' if r['day'] == C.today().isoformat() else ''
                print(f"{r['day']}  {r['n']:3d} filters  {r['text']}{mark}")
        elif args.cmd == 'invite' and args.sub == 'new':
            code = args.code or secrets.token_urlsafe(6)
            try:
                db.execute('INSERT INTO invites (code, uses_left, note) VALUES (?, ?, ?)', (code, args.uses, args.note))
            except sqlite3.IntegrityError:
                raise SystemExit(f'invite {code!r} exists')
            print(f'{code}  ({args.uses} uses)')
        elif args.cmd == 'invite':
            for r in db.execute('SELECT * FROM invites'):
                print(f"{r['code']}  {r['uses_left']} uses left  {r['note']}")
        elif args.cmd == 'makers':
            for r in db.execute('SELECT m.id, m.name, m.created, COUNT(s.id) n FROM makers m '
                                'LEFT JOIN submissions s ON s.maker = m.id GROUP BY m.id ORDER BY m.id'):
                print(f"{r['id']:4d}  {r['name']:30s}  {r['n']:3d} filters  joined {r['created']}")
        elif args.cmd in ('hide', 'unhide'):
            status = 'hidden' if args.cmd == 'hide' else 'ready'
            if db.execute('UPDATE submissions SET status = ? WHERE id = ?', (status, args.id)).rowcount == 0:
                raise SystemExit(f'no submission {args.id}')
            print(f'submission {args.id}: {status}')


if __name__ == '__main__':
    main()
