#!/usr/bin/env python3
"""Write looks.js: the CS180 looks from filters/looks/ built into the web app.

The web app can't read a folder, so the looks' reference statistics are embedded in looks.js.
Run this after adding or changing a look (make_filter.py, tune.py):

    python3 filter_studio/build_looks.py           # rewrite looks.js
    python3 filter_studio/build_looks.py --check   # exit 1 if looks.js is out of date
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOOKS_DIR = HERE.parent / 'filters' / 'looks'
OUT = HERE / 'looks.js'

HEADER = ('/* Your CS180 looks (from filters/looks/), built in so they work without loading files.\n'
          ' * Each is the color statistics of a reference photo; the app fits it to whatever photo you edit.\n'
          ' * Made by build_looks.py: edit the looks there, not this file. */\n')


def _round(x):
    if isinstance(x, list):
        return [_round(v) for v in x]
    return round(x, 6)


def build():
    looks = {}
    for path in sorted(LOOKS_DIR.glob('*.json')):
        look = json.loads(path.read_text())
        if look.get('format') != 'photofilter-1':
            continue
        stats = look['stats']['global']
        looks[look.get('name', path.stem)] = {k: _round(v) for k, v in stats.items()}
    return HEADER + 'window.BUILTIN_LOOKS = ' + json.dumps(looks, separators=(',', ':')) + ';\n'


def main():
    text = build()
    if '--check' in sys.argv[1:]:
        if not OUT.exists() or OUT.read_text() != text:
            print('looks.js is out of date: run python3 filter_studio/build_looks.py')
            sys.exit(1)
        print('looks.js is up to date')
        return
    OUT.write_text(text)
    print(f'wrote {OUT.name} ({text.count(chr(123) + chr(34) + "light_q")} looks)')


if __name__ == '__main__':
    main()
