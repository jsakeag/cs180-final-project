"""Browser vs Python renderer parity: every starter stack (grain off), face lens and colour look on every test photo.

    FILTERS_DEV=1 .venv/bin/uvicorn app.main:app --port 8811 &      # from platform/
    .venv/bin/python tests/parity.py http://127.0.0.1:8811

Renders in headless Chrome (tests/web/parity.html) and with filters/layers.py, and prints the mean and 99th
percentile absolute difference (0-255 scale) per case. Exits 1 if any mean is over the threshold.
"""
import base64
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / 'filters'))
import layers as L  # noqa: E402

CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
MEAN_MAX = 3.0


def main(server):
    dom = subprocess.run([CHROME, '--headless=new', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
                          '--virtual-time-budget=30000', '--dump-dom', f'{server}/test/parity.html'],
                         capture_output=True, text=True, timeout=180).stdout
    m = re.search(r'<pre id="out">(\{.*?\})</pre>', dom, re.S)
    if not m:
        raise SystemExit('browser render failed:\n' + dom[-2000:])
    browser = json.loads(m.group(1).replace('&amp;', '&'))
    starters = {s['name']: s for s in json.loads(subprocess.run(['curl', '-s', f'{server}/api/starters'],
                                                                capture_output=True, text=True).stdout)}
    worst = 0.
    for key, url in sorted(browser.items()):
        name, photo = key.split('/')
        look = None
        if isinstance(url, dict):                       # a colour look: {png, look}
            url, look = url['png'], url['look']
        got = np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(',')[1]))).convert('RGB'), 'float32')
        img = np.asarray(Image.open(ROOT / 'filters' / 'testphotos' / f'{photo}.jpg').convert('RGB'), 'float32') / 255
        face_file = ROOT / 'filters' / 'testphotos' / f'{photo}_face.npy'
        face = np.load(face_file) if face_file.exists() else None
        if look is not None:
            import bundle as Bn
            want = Bn.Renderer(Bn.validate({'format': Bn.FORMAT, 'title': 'parity', 'look': look}))(img, face)
            want = np.clip(want, 0, 1) * 255
        elif name.startswith('lens:'):
            import facemesh as fm
            lens = fm.new_lens(name[5:], fm.PRESETS[name[5:]])
            want = np.clip(fm.warp(np.ascontiguousarray(img), face, fm.apply_lens(face, lens)), 0, 1) * 255
        else:
            import bundle as Bn
            stack = {'layers': [dict(l) for l in starters[name]['layers'] if l['type'] != 'grain']}
            for l in stack['layers']:
                if l['type'] == 'paint':
                    l['texture'] = Bn._asset_rgba(l.pop('_b64'))
            want = L.Stack(stack)(img, face) * 255
        d = np.abs(got - want)
        mean, p99 = float(d.mean()), float(np.percentile(d, 99))
        worst = max(worst, mean)
        print(f'{key:30s} mean {mean:5.2f}  p99 {p99:6.2f}' + ('   <-- over' if mean > MEAN_MAX else ''))
    print(f'worst mean {worst:.2f} (threshold {MEAN_MAX})')
    return 1 if worst > MEAN_MAX else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8811'))
