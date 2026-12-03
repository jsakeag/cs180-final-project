#!/usr/bin/env python3
"""Build the fixed test photos from sources.json (run locally; needs mediapipe for the face landmarks):

    python3 filters/testphotos/build.py

For each entry: the photo at most 768 px on the long edge (<name>.jpg), a small thumbnail for the editor
(<name>_thumb.jpg) and, for faces, the 478 landmarks (<name>_face.npy / .json). Writes photos.json, the manifest
the site and the renderer read (names, which have faces, credits). Existing photos are kept, so their names (and
already-rendered previews) stay valid. Kodak images come from data/kodak (python3 get_sample_photos.py), the people
from data/Humans (the Kaggle "Human Faces" dataset, downloaded by hand); picsum (Unsplash) photos are downloaded.
"""
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
LONG_EDGE, THUMB_EDGE = 768, 160
KAGGLE = {'author': 'Kaggle “Human Faces” dataset', 'url': 'https://www.kaggle.com/datasets/ashwingupta3012/human-faces',
          'license': 'Dataset of web photos; individual photographers not listed'}


def picsum_info():
    info = {}
    for page in range(1, 20):
        req = urllib.request.Request(f'https://picsum.photos/v2/list?page={page}&limit=100',
                                     headers={'User-Agent': 'cs180-test-photos'})
        d = json.loads(urllib.request.urlopen(req, timeout=30).read())
        if not d:
            break
        info.update({p['id']: p for p in d})
    return info


def main():
    import facemesh as fm
    sources = json.loads((HERE / 'sources.json').read_text())
    tracker = fm.FaceTracker(video=False, smooth=0)
    picsum = None
    manifest = []
    for s in sources:
        kind, ref = s['source'].split(':', 1)
        jpg = HERE / f"{s['name']}.jpg"
        if kind == 'kodak':
            credit = {'author': 'Kodak', 'url': 'https://r0k.us/graphics/kodak/', 'license': 'Kodak test images'}
            if not jpg.exists():
                im = cv2.imread(str(ROOT / 'data' / 'kodak' / f'{ref}.png'))
                if im is None:
                    raise SystemExit(f'missing data/kodak/{ref}.png: run python3 get_sample_photos.py')
                cv2.imwrite(str(jpg), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        elif kind == 'kaggle':
            credit = KAGGLE
            if not jpg.exists():
                im = cv2.imread(str(ROOT / 'data' / 'Humans' / ref))
                if im is None:
                    raise SystemExit(f'missing data/Humans/{ref}: download the Kaggle "Human Faces" dataset there')
                k = min(1, LONG_EDGE / max(im.shape[:2]))
                im = cv2.resize(im, (round(im.shape[1] * k), round(im.shape[0] * k)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(jpg), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        else:
            picsum = picsum or picsum_info()
            p = picsum[ref]
            credit = {'author': p['author'], 'url': p['url'], 'license': 'Unsplash License'}
            if not jpg.exists():
                k = LONG_EDGE / max(p['width'], p['height'])
                w, h = round(p['width'] * k), round(p['height'] * k)
                req = urllib.request.Request(f'https://picsum.photos/id/{ref}/{w}/{h}.jpg',
                                             headers={'User-Agent': 'cs180-test-photos'})
                im = cv2.imdecode(np.frombuffer(urllib.request.urlopen(req, timeout=60).read(), np.uint8), cv2.IMREAD_COLOR)
                cv2.imwrite(str(jpg), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        im = cv2.imread(str(jpg))
        h, w = im.shape[:2]
        k = THUMB_EDGE / max(h, w)
        cv2.imwrite(str(HERE / f"{s['name']}_thumb.jpg"), cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        if s['face']:
            npy = HERE / f"{s['name']}_face.npy"
            if not npy.exists():
                pts = tracker(im)
                if pts is None:
                    raise SystemExit(f"no face found in {s['name']}")
                np.save(npy, pts.astype('float32'))
            pts = np.load(npy)
            npy.with_suffix('.json').write_text(json.dumps(np.round(pts.astype(float), 3).tolist(), separators=(',', ':')))
        manifest.append({'name': s['name'], 'face': s['face'], 'width': w, 'height': h, **credit})
        print(f"{s['name']:14s} {w}x{h}  {'face' if s['face'] else ''}")
    (HERE / 'photos.json').write_text(json.dumps(manifest, indent=1))
    print(f'{len(manifest)} photos -> photos.json')


if __name__ == '__main__':
    main()
