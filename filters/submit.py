#!/usr/bin/env python3
"""Submit a filter to Filter of the Day.

    python3 submit.py --token TOKEN                     # once: save your upload token (shown in the editor after your first post)
    python3 submit.py --prompt                          # today's prompt
    python3 submit.py --look looks/golden.json --stack stacks/film.json --title "Golden hour" --dry-run
    python3 submit.py --look looks/golden.json --stack stacks/film.json --title "Golden hour"

A filter is any mix of a colour look (make_filter.py), a face lens (camera.py,
w) and an effect stack (stacks/, including face paint). --dry-run renders it
on the site's test photos into out/ without uploading. Only the filter is
uploaded: numbers and drawings, never your photos (a look's reference photo
path is removed too).
"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import bundle as B

HERE = Path(__file__).parent
DEFAULT_SERVER = 'https://filters.142-93-20-186.sslip.io'
CONFIG = Path.home() / '.config' / 'filter-of-the-day.json'


def load_config():
    try:
        return json.loads(CONFIG.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def request(server, path, token=None, data=None):
    req = urllib.request.Request(server.rstrip('/') + path, data=data, method='POST' if data is not None else 'GET')
    req.add_header('User-Agent', 'filter-of-the-day-submit/1')
    if token:
        req.add_header('Authorization', f'Bearer {token}')
    if data is not None:
        req.add_header('Content-Type', 'application/json')
    try:
        with urllib.request.urlopen(req, timeout=240) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get('detail', '')
        except ValueError:
            detail = ''
        raise SystemExit(f'server said {e.code}: {detail or e.reason}')
    except urllib.error.URLError as e:
        raise SystemExit(f"couldn't reach {server}: {e.reason}")


def preview_sheet(outdir):
    import numpy as np
    import photofilter as pf
    ims = [pf.load_image(outdir / f'{n}_thumb.jpg') for n in B.PHOTO_NAMES]
    h = max(i.shape[0] for i in ims)
    ims = [np.pad(i, ((0, h - i.shape[0]), (0, 6), (0, 0)), constant_values=1) for i in ims]
    pf.save_image(np.concatenate(ims, 1), outdir / 'sheet.jpg')
    return outdir / 'sheet.jpg'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--look', help='colour look .json (looks/)')
    ap.add_argument('--lens', help='face lens .json (lenses/)')
    ap.add_argument('--stack', help='effect stack .json (stacks/)')
    ap.add_argument('--title', help='name shown on the site (up to 60 characters)')
    ap.add_argument('--dry-run', action='store_true', help='render on the test photos locally; no upload')
    ap.add_argument('--save', help='also write the bundle .json here')
    ap.add_argument('--prompt', action='store_true', help="show today's prompt and exit")
    ap.add_argument('--token', help='save your upload token (shown in the editor after your first post) and exit')
    ap.add_argument('--server', help=f'site address (default {DEFAULT_SERVER}); saved with --token')
    args = ap.parse_args()

    cfg = load_config()
    server = args.server or cfg.get('server') or DEFAULT_SERVER
    if args.token:
        me = request(server, '/api/prompt/today', args.token)
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(json.dumps({'server': server, 'token': args.token}))
        CONFIG.chmod(0o600)
        print(f"saved: you're {me['maker']} on {server}")
        print(f"today ({me['day']}): {me['text'] or 'no prompt yet'}")
        return
    if args.prompt:
        p = request(server, '/api/prompt/today')
        print(f"{p['day']}: {p['text'] or 'no prompt yet'}")
        return
    if not (args.look or args.lens or args.stack):
        ap.error('give at least one of --look, --lens, --stack')
    if not args.title:
        ap.error('--title is required')

    try:
        b = B.make(args.title, look=args.look, lens=args.lens, stack=args.stack)
    except (B.BundleError, OSError, ValueError) as e:
        raise SystemExit(f'not a valid filter: {e}')
    text = json.dumps(b)
    if len(text) > B.MAX_BYTES:
        raise SystemExit(f'the filter is {len(text) / 1e6:.1f} MB; the limit is {B.MAX_BYTES / 1e6:.0f} MB '
                         '(paint / texture images are the big part)')
    if args.save:
        Path(args.save).write_text(text)
        print(f'bundle -> {args.save}')
    if args.dry_run:
        slug = re.sub(r'[^A-Za-z0-9]+', '_', args.title).strip('_').lower() or 'filter'
        outdir = HERE / 'out' / f'preview_{slug}'
        B.render_previews(b, outdir)
        print(f'previews -> {outdir}/  (all four side by side: {preview_sheet(outdir)})')
        return
    token = cfg.get('token')
    if not token:
        raise SystemExit('no upload token: post once from the editor on the site to get one, then python3 submit.py --token TOKEN')
    p = request(server, '/api/prompt/today', token)
    if not p['text']:
        raise SystemExit('there is no prompt today, so nothing to submit to')
    print(f"submitting \"{b['title']}\" to {p['day']}: {p['text']}  (rendering on the server takes a few seconds)")
    r = request(server, '/api/submissions', token, text.encode())
    print(f"done: {r['url']}")


if __name__ == '__main__':
    sys.exit(main())
