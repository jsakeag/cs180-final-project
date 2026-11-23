#!/usr/bin/env python3
"""Download sample photos into data/ (gitignored).

    python3 get_sample_photos.py            # Kodak (24) + picsum (100)
    python3 get_sample_photos.py --picsum 300

data/kodak/   the 24 Kodak Lossless True Color test images (768x512 PNG), r0k.us/graphics/kodak
data/picsum/  Unsplash photos via picsum.photos, 1600 px long edge (Unsplash License);
              authors in data/picsum/CREDITS.md
"""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(__file__).parent / 'data'


def fetch(url, dst):
    if dst.exists():
        return
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            dst.write_bytes(r.read())
    except Exception as e:
        print(f'failed: {dst.name} ({e})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--picsum', type=int, default=100, help='number of picsum photos (default 100)')
    ap.add_argument('--edge', type=int, default=1600, help='picsum long edge in px (default 1600)')
    args = ap.parse_args()

    jobs = []
    kodak = DATA / 'kodak'
    kodak.mkdir(parents=True, exist_ok=True)
    for i in range(1, 25):
        jobs.append((f'http://r0k.us/graphics/kodak/kodak/kodim{i:02d}.png', kodak / f'kodim{i:02d}.png'))

    picsum = DATA / 'picsum'
    picsum.mkdir(parents=True, exist_ok=True)
    photos, page = [], 1
    while len(photos) < args.picsum:
        with urllib.request.urlopen(f'https://picsum.photos/v2/list?page={page}&limit=100', timeout=60) as r:
            batch = json.load(r)
        if not batch:
            break
        photos += batch
        page += 1
    photos = photos[:args.picsum]
    credits = ['# picsum.photos (Unsplash photos, Unsplash License)', '',
               '| file | author | source |', '|---|---|---|']
    for p in photos:
        w, h = p['width'], p['height']
        s = args.edge / max(w, h)
        name = f"picsum_{int(p['id']):04d}.jpg"
        jobs.append((f"https://picsum.photos/id/{p['id']}/{round(w * s)}/{round(h * s)}.jpg", picsum / name))
        credits.append(f"| {name} | {p['author']} | {p['url']} |")
    (picsum / 'CREDITS.md').write_text('\n'.join(credits) + '\n')

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(lambda j: fetch(*j), jobs))
    print(f'{len(list(kodak.glob("*.png")))} Kodak + {len(list(picsum.glob("*.jpg")))} picsum photos in {DATA}')


if __name__ == '__main__':
    main()
