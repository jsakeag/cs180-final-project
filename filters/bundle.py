#!/usr/bin/env python3
"""Filter bundles: one JSON file holding a whole filter (look + lens + effect stack + paint images).

    python bundle.py render bundle.json outdir/      # previews on the fixed test photos (what the server runs),
                                                     # plus outdir/look.cube if it has a colour look

A bundle is what submit.py uploads and the server renders. Everything in it is
checked by validate() before use, since uploads can't be trusted: known keys
only, numbers finite and in range, sizes capped. Nothing local leaks in: a
look's source path is dropped and paint / texture files are embedded.

    {"format": "filter-bundle-1", "title": "...", "prompt": "2026-12-03",
     "look": {...} | null, "lens": {...} | null, "stack": {...} | null,
     "assets": {"name.png": "<base64 PNG>"}}

Parts are applied in the camera app's order: lens, then look, then stack.
"""
import base64
import binascii
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FORMAT = 'filter-bundle-1'
MAX_BYTES = 2_000_000           # whole bundle JSON
MAX_ASSET_BYTES = 1_500_000
MAX_ASSETS = 8
MAX_ASSET_PX = 2048
MAX_LAYERS = 12
MAX_OPS = 20
MAX_OFFSET = 2.                 # lens drags, in face units (eye distances); the web editor clamps to the same
ASSET_RE = re.compile(r'^[A-Za-z0-9_.-]{1,40}\.png$')
PHOTOS = HERE / 'testphotos'


def photo_list():
    """The fixed test photos (testphotos/photos.json, made by testphotos/build.py). FILTERS_PHOTOS=a,b,... limits
    them to those names (the tests use it to stay quick)."""
    import os
    photos = json.loads((PHOTOS / 'photos.json').read_text())
    only = [n for n in os.environ.get('FILTERS_PHOTOS', '').split(',') if n]
    return [p for p in photos if not only or p['name'] in only]


PHOTO_NAMES = [p['name'] for p in photo_list()]
THUMB_EDGE = 400


class BundleError(ValueError):
    pass


# --------------------------------------------------------------------------
# Small checkers
# --------------------------------------------------------------------------
def _num(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise BundleError(f'{what}: expected a number in [{lo}, {hi}], got {v!r}')
    return float(v)


def _int(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise BundleError(f'{what}: expected an integer in [{lo}, {hi}], got {v!r}')
    return v


def _array(v, shape, lo, hi, what):
    try:
        a = np.asarray(v, dtype='float64')
    except (TypeError, ValueError):
        raise BundleError(f'{what}: expected numbers') from None
    if a.shape != shape:
        raise BundleError(f'{what}: expected shape {shape}, got {a.shape}')
    if not np.isfinite(a).all() or a.min(initial=lo) < lo or a.max(initial=hi) > hi:
        raise BundleError(f'{what}: numbers must be finite and in [{lo}, {hi}]')
    return a.tolist()


def _dict(v, what):
    if not isinstance(v, dict):
        raise BundleError(f'{what}: expected an object')
    return v


def _keys(d, allowed, what):
    extra = set(d) - set(allowed)
    if extra:
        raise BundleError(f'{what}: unknown keys {sorted(extra)}')


def _str(v, max_len, what):
    if not isinstance(v, str) or len(v) > max_len:
        raise BundleError(f'{what}: expected text up to {max_len} characters')
    return v


def _color(v, what):
    if isinstance(v, str):
        if not re.fullmatch(r'#?[0-9a-fA-F]{6}', v):
            raise BundleError(f'{what}: expected "#rrggbb"')
        return v
    return _array(v, (3,), 0, 255, what)


# --------------------------------------------------------------------------
# Parts
# --------------------------------------------------------------------------
CONTROL_RANGES = dict(strength=(0, 1), tone=(0, 1), color=(0, 1), exposure=(-2, 2), temperature=(-1, 1),
                      tint=(-1, 1), contrast=(-.5, .5), saturation=(0, 2), vibrance=(-.5, .5), clarity=(-.5, .5),
                      texture=(-.5, .5), shadow_hue=(0, 360), shadow_amt=(0, 1), highlight_hue=(0, 360),
                      highlight_amt=(0, 1), fade=(0, 1), mix=(0, 1))
STATS_SHAPES = dict(light_q=(25,), rgb_q=(3, 25), zone_mean=(5, 3), zone_weight=(5,))
HSL_BANDS = ['red', 'orange', 'yellow', 'green', 'aqua', 'blue', 'purple', 'magenta']
REGIONS = ['subject', 'foreground', 'background']


def check_look(look):
    look = _dict(look, 'look')
    _keys(look, ['format', 'name', 'source', 'stats', 'region_coverage', 'controls', 'hsl', 'local'], 'look')
    if look.get('format') != 'photofilter-1':
        raise BundleError('look: not a filter made by make_filter.py')
    stats = _dict(look.get('stats'), 'look.stats')
    _keys(stats, ['global'] + REGIONS, 'look.stats')
    if 'global' not in stats:
        raise BundleError('look.stats: missing "global"')
    out_stats = {}
    for region, st in stats.items():
        st = _dict(st, f'look.stats.{region}')
        _keys(st, STATS_SHAPES, f'look.stats.{region}')
        out_stats[region] = {k: _array(st.get(k), shape, -1, 2 if k != 'zone_weight' else 1e9,
                                       f'look.stats.{region}.{k}') for k, shape in STATS_SHAPES.items()}
    controls = _dict(look.get('controls', {}), 'look.controls')
    _keys(controls, list(CONTROL_RANGES) + ['zones'], 'look.controls')
    out_controls = {k: _num(v, *CONTROL_RANGES[k], f'look.controls.{k}') for k, v in controls.items() if k != 'zones'}
    if 'zones' in controls:
        out_controls['zones'] = _array(controls['zones'], (5,), -.2, .2, 'look.controls.zones')
    hsl = _dict(look.get('hsl', {}), 'look.hsl')
    _keys(hsl, HSL_BANDS, 'look.hsl')
    out_hsl = {}
    for band, v in hsl.items():
        h, s, l_ = _array(v, (3,), -180, 180, f'look.hsl.{band}')
        out_hsl[band] = [h, _num(s, -1, 1, f'look.hsl.{band} saturation'), _num(l_, -1, 1, f'look.hsl.{band} lightness')]
    local = _dict(look.get('local', {}), 'look.local')
    _keys(local, REGIONS, 'look.local')
    out_local = {}
    for region, v in local.items():
        v = _dict(v, f'look.local.{region}')
        _keys(v, ['strength', 'exposure', 'saturation'], f'look.local.{region}')
        rng = dict(strength=(0, 1), exposure=(-2, 2), saturation=(0, 2))
        out_local[region] = {k: _num(x, *rng[k], f'look.local.{region}.{k}') for k, x in v.items()}
    return {'format': 'photofilter-1', 'name': _str(look.get('name', 'look'), 60, 'look.name'),
            'stats': out_stats, 'controls': out_controls, 'hsl': out_hsl, 'local': out_local}   # no source path


GROUP_NAMES = ['right_eye', 'left_eye', 'lips', 'nose', 'oval']


def _at(v, what):
    items = [v] if isinstance(v, (str, int)) else v
    if not isinstance(items, list) or not 1 <= len(items) <= 50:
        raise BundleError(f'{what}: expected a landmark group name, index or a short list of them')
    for x in items:
        if isinstance(x, str):
            if x not in GROUP_NAMES:
                raise BundleError(f'{what}: unknown group {x!r}; have: {", ".join(GROUP_NAMES)}')
        else:
            _int(x, 0, 477, what)
    return v


def check_lens(lens):
    lens = _dict(lens, 'lens')
    _keys(lens, ['format', 'name', 'ops', 'offsets', 'path'], 'lens')
    if lens.get('format') != 'facelens-1':
        raise BundleError('lens: not a face lens')
    ops = lens.get('ops') or []
    if not isinstance(ops, list) or len(ops) > MAX_OPS:
        raise BundleError(f'lens.ops: expected a list of up to {MAX_OPS}')
    out_ops = []
    for i, op in enumerate(ops):
        op, w = _dict(op, f'lens.ops[{i}]'), f'lens.ops[{i}]'
        kind = op.get('type')
        if kind == 'bulge':
            _keys(op, ['type', 'at', 'radius', 'amount'], w)
            out_ops.append(dict(type=kind, at=_at(op.get('at'), w + '.at'), radius=_num(op.get('radius'), .01, 2, w),
                                amount=_num(op.get('amount'), -2, 2, w)))
        elif kind == 'move':
            _keys(op, ['type', 'at', 'by', 'radius'], w)
            at = op.get('at')
            if not isinstance(at, list) or not all(isinstance(x, int) for x in at):
                raise BundleError(f'{w}.at: expected a list of landmark indices')
            out_ops.append(dict(type=kind, at=_at(at, w + '.at'), by=_array(op.get('by'), (2,), -1, 1, w + '.by'),
                                radius=_num(op.get('radius'), .01, 2, w)))
        elif kind == 'squeeze':
            _keys(op, ['type', 'amount'], w)
            out_ops.append(dict(type=kind, amount=_num(op.get('amount'), -1, 1, w)))
        elif kind == 'stretch':
            _keys(op, ['type', 'by'], w)
            out_ops.append(dict(type=kind, by=_array(op.get('by'), (2,), -.5, .5, w + '.by')))
        elif kind == 'swirl':
            _keys(op, ['type', 'at', 'radius', 'amount'], w)
            out_ops.append(dict(type=kind, at=_at(op.get('at'), w + '.at'), radius=_num(op.get('radius'), .01, 2, w),
                                amount=_num(op.get('amount'), -6.3, 6.3, w)))
        else:
            raise BundleError(f'{w}: unknown lens op {kind!r}')
    offsets = lens.get('offsets')
    if offsets is not None:
        # Dragging adds up, so big edits can go past the limit: clip them (camera.py lenses have no limit).
        # Only non-numbers are an error.
        try:
            a = np.asarray(offsets, dtype='float64')
        except (TypeError, ValueError):
            raise BundleError('lens.offsets: expected numbers') from None
        if a.shape != (478, 2) or not np.isfinite(a).all():
            raise BundleError('lens.offsets: expected 478 x 2 finite numbers')
        offsets = np.clip(a, -MAX_OFFSET, MAX_OFFSET).tolist()
    return {'format': 'facelens-1', 'name': _str(lens.get('name', 'lens'), 60, 'lens.name'),
            'ops': out_ops, 'offsets': offsets}


LAYER_PARAMS = {        # type -> {param: (lo, hi)}; strings / colours handled below
    'glow': dict(radius=(0, .2), threshold=(0, 1), intensity=(0, 3)),
    'blur': dict(radius=(0, .1)),
    'mono': {},
    'grain': dict(amount=(0, 1), size=(1, 20), seed=(0, 2**31)),
    'vignette': dict(amount=(0, 1), radius=(0, 2), softness=(0, 2)),
    'solid': {},
    'gradient': dict(angle=(-360, 360)),
    'image': {},
    'paint': {},
}


def check_stack(stack, assets):
    import layers as L
    stack = _dict(stack, 'stack')
    _keys(stack, ['format', 'name', 'layers'], 'stack')
    if stack.get('format', L.STACK_FORMAT) != L.STACK_FORMAT:
        raise BundleError('stack: not an effect stack')
    layers = stack.get('layers')
    if not isinstance(layers, list) or not 1 <= len(layers) <= MAX_LAYERS:
        raise BundleError(f'stack.layers: expected 1 to {MAX_LAYERS} layers')
    out = []
    for i, layer in enumerate(layers):
        layer, w = _dict(layer, f'stack.layers[{i}]'), f'stack.layers[{i}]'
        kind = layer.get('type')
        if kind not in LAYER_PARAMS:
            raise BundleError(f'{w}: unknown layer type {kind!r}')
        params = LAYER_PARAMS[kind]
        allowed = ['type', 'blend', 'opacity', 'visible', 'mask', *params]
        allowed += {'vignette': ['color'], 'solid': ['color'], 'gradient': ['colors'], 'grain': ['mono'],
                    'image': ['path'], 'paint': ['path']}.get(kind, [])
        _keys(layer, allowed, w)
        o = {'type': kind, 'blend': _str(layer.get('blend', 'normal'), 20, w + '.blend'),
             'opacity': _num(layer.get('opacity', 1), 0, 1, w + '.opacity'),
             'visible': bool(layer.get('visible', True))}
        for k, (lo, hi) in params.items():
            if k in layer:
                o[k] = _int(layer[k], lo, hi, f'{w}.{k}') if k == 'seed' else _num(layer[k], lo, hi, f'{w}.{k}')
        if 'color' in layer:
            o['color'] = _color(layer['color'], w + '.color')
        if 'colors' in layer:
            cs = layer['colors']
            if not isinstance(cs, list) or not 2 <= len(cs) <= 8:
                raise BundleError(f'{w}.colors: expected 2 to 8 colours')
            o['colors'] = [_color(c, f'{w}.colors') for c in cs]
        if 'mono' in layer:
            o['mono'] = bool(layer['mono'])
        if kind in ('image', 'paint'):
            path = _str(layer.get('path', ''), 60, w + '.path')
            if not path.startswith('asset:') or path[6:] not in assets:
                raise BundleError(f'{w}.path: must name an image in the bundle ("asset:<name>.png")')
            o['path'] = path
        if 'mask' in layer:
            m = layer['mask']
            if isinstance(m, dict):
                _keys(m, ['face', 'feather', 'grow', 'invert'], w + '.mask')
                if 'feather' in m:
                    _num(m['feather'], 0, 1, w + '.mask.feather')
                if 'grow' in m:
                    _num(m['grow'], -1, 1, w + '.mask.grow')
            o['mask'] = m
        out.append(o)
    result = {'format': L.STACK_FORMAT, 'name': _str(stack.get('name', 'stack'), 60, 'stack.name'), 'layers': out}
    try:
        L.check_stack(json.loads(json.dumps(result)))    # blend modes, mask regions, paint rules
    except ValueError as e:
        raise BundleError(f'stack: {e}') from None
    return result


def check_assets(assets):
    from PIL import Image
    assets = _dict(assets or {}, 'assets')
    if len(assets) > MAX_ASSETS:
        raise BundleError(f'assets: at most {MAX_ASSETS} images')
    out = {}
    for name, data in assets.items():
        if not ASSET_RE.match(name):
            raise BundleError(f'assets: bad name {name!r} (letters, digits, _ . - and .png)')
        try:
            raw = base64.b64decode(_str(data, MAX_ASSET_BYTES * 4 // 3 + 8, f'assets.{name}'), validate=True)
        except binascii.Error:
            raise BundleError(f'assets.{name}: not base64') from None
        if len(raw) > MAX_ASSET_BYTES:
            raise BundleError(f'assets.{name}: larger than {MAX_ASSET_BYTES} bytes')
        try:
            with Image.open(io.BytesIO(raw)) as im:     # size from the header, before decoding pixels
                if im.format != 'PNG' or max(im.size) > MAX_ASSET_PX:
                    raise BundleError(f'assets.{name}: must be a PNG up to {MAX_ASSET_PX} px')
                im.verify()
        except BundleError:
            raise
        except Exception:
            raise BundleError(f'assets.{name}: not a readable PNG') from None
        out[name] = data
    return out


def validate(bundle):
    """Untrusted bundle (dict) -> clean bundle (dict). Raises BundleError with a message for the uploader."""
    b = _dict(bundle, 'bundle')
    _keys(b, ['format', 'title', 'prompt', 'look', 'lens', 'stack', 'assets'], 'bundle')
    if b.get('format') != FORMAT:
        raise BundleError(f'bundle: format must be {FORMAT!r}')
    title = _str(b.get('title', ''), 60, 'title').strip()
    if not title:
        raise BundleError('title: required')
    prompt = b.get('prompt')
    if prompt is not None and not (isinstance(prompt, str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', prompt)):
        raise BundleError('prompt: expected a date like 2026-12-03')
    assets = check_assets(b.get('assets'))
    out = {'format': FORMAT, 'title': title, 'prompt': prompt,
           'look': check_look(b['look']) if b.get('look') is not None else None,
           'lens': check_lens(b['lens']) if b.get('lens') is not None else None,
           'stack': check_stack(b['stack'], assets) if b.get('stack') is not None else None}
    if not (out['look'] or out['lens'] or out['stack']):
        raise BundleError('bundle: needs at least one of look, lens, stack')
    used = {layer['path'][6:] for layer in (out['stack'] or {}).get('layers', []) if 'path' in layer}
    out['assets'] = {k: v for k, v in assets.items() if k in used}
    return out


def loads(text):
    """Bundle JSON text (or bytes) -> clean bundle. Size-checked before parsing."""
    if len(text) > MAX_BYTES:
        raise BundleError(f'bundle: larger than {MAX_BYTES // 1_000_000} MB')
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        raise BundleError('bundle: not valid JSON') from None
    return validate(data)


# --------------------------------------------------------------------------
# Making a bundle from local files (desktop side)
# --------------------------------------------------------------------------
def make(title, look=None, lens=None, stack=None, prompt=None):
    """Build a bundle from local file paths. Embeds paint / texture images; drops local paths."""
    b = {'format': FORMAT, 'title': title, 'prompt': prompt, 'look': None, 'lens': None, 'stack': None,
         'assets': {}}
    if look:
        d = json.loads(Path(look).read_text())
        d.pop('source', None)                           # a path on this machine
        b['look'] = d
    if lens:
        d = json.loads(Path(lens).read_text())
        d.pop('path', None)
        b['lens'] = d
    if stack:
        stack = Path(stack)
        d = json.loads(stack.read_text())
        for layer in d.get('layers', []):
            if layer.get('type') in ('paint', 'image') and 'path' in layer:
                p = Path(layer['path'])
                if not p.is_absolute():
                    p = p if p.exists() else (HERE / p if (HERE / p).exists() else stack.parent / p)
                name = re.sub(r'[^A-Za-z0-9_.-]', '_', p.stem)[:30] + '.png'
                k = 1
                while name in b['assets']:
                    name, k = f'{p.stem[:27]}_{k}.png', k + 1
                b['assets'][name] = _png_b64(p)
                layer['path'] = f'asset:{name}'
        b['stack'] = d
    return validate(b)


def _png_b64(path):
    from PIL import Image
    with Image.open(path) as im:
        if im.format != 'PNG':                          # textures may be JPEGs: re-encode
            buf = io.BytesIO()
            im.convert('RGBA').save(buf, 'PNG')
            return base64.b64encode(buf.getvalue()).decode()
    return base64.b64encode(Path(path).read_bytes()).decode()


# --------------------------------------------------------------------------
# Rendering (the server runs this in a subprocess)
# --------------------------------------------------------------------------
def _asset_rgba(data):
    import cv2
    raw = np.frombuffer(base64.b64decode(data), np.uint8)
    im = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
    elif im.shape[2] == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
    return cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA).astype('float32') / 255


class Renderer:
    """A validated bundle, ready to render on photos."""

    def __init__(self, bundle):
        import facemesh as fm
        import layers as L
        import photofilter as pf
        self.b = bundle
        self.lens = None
        if bundle['lens']:
            self.lens = fm.new_lens(bundle['lens']['name'], bundle['lens']['ops'])
            if bundle['lens']['offsets'] is not None:
                self.lens['offsets'][:] = np.asarray(bundle['lens']['offsets'], 'float32')
        self.look = None
        if bundle['look']:
            f = json.loads(json.dumps(bundle['look']))
            f['local'] = {k: {**pf.DEFAULT_LOCAL, **f['local'].get(k, {})} for k in pf.REGIONS}
            f['controls'] = {**pf.DEFAULT_CONTROLS, **f['controls']}
            f['hsl'] = {**pf.DEFAULT_HSL, **f['hsl']}
            self.look = f
        self.stack = None
        if bundle['stack']:
            import facepaint as fp
            st = json.loads(json.dumps(bundle['stack']))
            for layer in st['layers']:
                if 'path' in layer:
                    rgba = _asset_rgba(bundle['assets'][layer.pop('path')[6:]])
                    if layer['type'] == 'paint':
                        import cv2
                        layer['texture'] = cv2.resize(rgba, (fp.TEX_W, fp.TEX_H), interpolation=cv2.INTER_AREA) \
                            if rgba.shape[:2] != (fp.TEX_H, fp.TEX_W) else rgba
                    else:
                        layer['rgba'] = rgba
            self.stack = L.Stack(st)

    def __call__(self, rgb, face=None):
        """Float sRGB photo + its landmarks (or None) -> filtered float sRGB."""
        import facemesh as fm
        import photofilter as pf
        dst = face
        if self.lens is not None and face is not None:
            dst = fm.apply_lens(face, self.lens)
            rgb = fm.warp(np.ascontiguousarray(rgb, dtype='float32'), face, dst)
        if self.look is not None:
            models = pf.fit(rgb, self.look)
            rgb = np.clip(pf.render(rgb, models, self.look['controls'], self.look['hsl']), 0, 1)
        if self.stack is not None:
            rgb = self.stack(rgb, dst)
        return np.clip(rgb, 0, 1)


def test_photos():
    """Yields (name, float sRGB, landmarks or None) for the fixed test photos, one at a time (30 photos as floats
    at once would be ~140 MB on a 458 MB server)."""
    import photofilter as pf
    for name in PHOTO_NAMES:
        face = PHOTOS / f'{name}_face.npy'
        yield name, pf.load_image(PHOTOS / f'{name}.jpg'), np.load(face) if face.exists() else None


def look_cube(bundle, size=33):
    """A bundle's colour look as .cube LUT text, for video and photo apps. A matched look depends on the picture it's
    fitted to, so it's fitted to all the test photos together (one model that suits many kinds of picture). Like any
    LUT it has only the global colour: no face lens, layers, face regions, clarity or texture."""
    import photofilter as pf
    f = Renderer({**bundle, 'lens': None, 'stack': None}).look
    n = pf.SAMPLES // max(1, len(PHOTO_NAMES)) + 1
    pixels = np.concatenate([pf.sample_pixels(pf.downsize(rgb, 320), n=n) for _, rgb, _ in test_photos()])
    lut = pf.bake_lut(pf.fit_model(pixels, f['stats']['global']), f['controls'], f['hsl'], size)
    title = re.sub(r'[^\w .-]+', '', bundle['title'])[:60] or 'filter'
    lines = [f'TITLE "{title}"', '# Made with Filter of the Day', f'LUT_3D_SIZE {size}',
             'DOMAIN_MIN 0.0 0.0 0.0', 'DOMAIN_MAX 1.0 1.0 1.0']
    lines += [f'{r:.6f} {g:.6f} {b:.6f}' for r, g, b in lut.reshape(-1, 3)]
    return '\n'.join(lines) + '\n'


def render_previews(bundle, outdir):
    """Render a validated bundle on every test photo -> outdir/<photo>.jpg and <photo>_thumb.jpg."""
    import cv2
    import photofilter as pf
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    r = Renderer(bundle)
    for name, rgb, face in test_photos():
        out = r(rgb, face)
        pf.save_image(out, outdir / f'{name}.jpg', quality=90)
        h, w = out.shape[:2]
        s = THUMB_EDGE / max(h, w)
        small = cv2.resize(out, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        pf.save_image(small, outdir / f'{name}_thumb.jpg', quality=85)
    return [name for name in PHOTO_NAMES]


def uses_face(bundle):
    """True if the filter changes faces (lens, face masks or paint): matchups then show a portrait."""
    layers = (bundle['stack'] or {}).get('layers', [])
    return bool(bundle['lens']) or any('mask' in l or l['type'] == 'paint' for l in layers)


def main():
    """python bundle.py check upload.json outdir/     what the server runs: validate, then write outdir/bundle.json
                                                     (clean) and meta.json. Nothing is rendered: the site draws
                                                     filters in the browser, on the viewer's webcam or photo.
       python bundle.py render bundle.json outdir/    previews on the test photos (local tools)
       python bundle.py prepare upload.json outdir/   check + render + the look as a .cube LUT
    Exit status 2 and a one-line reason on stderr if the bundle is invalid."""
    if len(sys.argv) != 4 or sys.argv[1] not in ('check', 'render', 'prepare'):
        raise SystemExit('usage: python bundle.py check|render|prepare bundle.json outdir/')
    cmd, src, outdir = sys.argv[1:]
    try:
        b = loads(Path(src).read_bytes())
    except BundleError as e:
        print(str(e), file=sys.stderr)
        raise SystemExit(2)
    out = Path(outdir)
    if cmd == 'check':
        out.mkdir(parents=True, exist_ok=True)
        (out / 'bundle.json').write_text(json.dumps(b))
        (out / 'meta.json').write_text(json.dumps({'title': b['title'], 'uses_face': uses_face(b),
                                                   'parts': [k for k in ('look', 'lens', 'stack') if b[k]]}))
        return
    render_previews(b, out)
    if b['look']:                                    # the look as a LUT, for the filter's page
        (out / 'look.cube').write_text(look_cube(b))
    if cmd == 'prepare':
        (out / 'bundle.json').write_text(json.dumps(b))
        (out / 'meta.json').write_text(json.dumps({'title': b['title'], 'uses_face': uses_face(b),
                                                   'parts': [k for k in ('look', 'lens', 'stack') if b[k]]}))


if __name__ == '__main__':
    main()
