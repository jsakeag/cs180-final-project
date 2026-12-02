"""Admin CLI (run on the server, as the app user, from platform/):

    python -m app.admin prompt add 2026-12-05 "Golden hour"
    python -m app.admin prompt queue prompts.txt      # one per line, filling the next days without a prompt
    python -m app.admin prompt list
    python -m app.admin makers
    python -m app.admin hide 12                       # take a submission down (and: unhide 12)
    python -m app.admin rerender                      # re-render every submission on the current test photos
"""
import argparse
import datetime as dt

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
    sp.add_parser('makers')
    sp.add_parser('rerender')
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
        elif args.cmd == 'makers':
            for r in db.execute('SELECT m.id, m.name, m.created, COUNT(s.id) n FROM makers m '
                                'LEFT JOIN submissions s ON s.maker = m.id GROUP BY m.id ORDER BY m.id'):
                print(f"{r['id']:4d}  {r['name']:30s}  {r['n']:3d} filters  joined {r['created']}")
        elif args.cmd == 'rerender':
            import subprocess
            import sys
            for d in sorted((p for p in C.SUBS.iterdir() if (p / 'bundle.json').exists()), key=lambda p: int(p.name)):
                r = subprocess.run([sys.executable, str(C.CODE / 'bundle.py'), 'render', str(d / 'bundle.json'), str(d)],
                                   cwd=C.CODE, capture_output=True, text=True)
                print(f'{d.name}: {"ok" if r.returncode == 0 else "FAILED " + r.stderr.strip()[-200:]}', flush=True)
        elif args.cmd in ('hide', 'unhide'):
            status = 'hidden' if args.cmd == 'hide' else 'ready'
            if db.execute('UPDATE submissions SET status = ? WHERE id = ?', (status, args.id)).rowcount == 0:
                raise SystemExit(f'no submission {args.id}')
            print(f'submission {args.id}: {status}')


if __name__ == '__main__':
    main()
