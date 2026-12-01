#!/usr/bin/env python3
"""Effect layers: Photoshop-style blend modes and a layer stack on top of a photo or webcam frame.

    python layers.py stacks/dreamy.json photo.jpg            # -> out/photo_dreamy.jpg
    python layers.py stacks/film.json a.jpg b.jpg --opacity 0.7

An effect stack is a list of layers composited bottom to top over the image,
each with a blend mode and an opacity, as in Photoshop's Layers palette. A
layer's pixels are made from the image below it (glow, blur, mono) or on their own
(grain, vignette, colour fill, gradient, a texture image). Stacks are JSON files in
stacks/:

    {"format": "layerstack-1", "name": "dreamy", "layers": [
        {"type": "glow", "blend": "screen", "opacity": 0.6, "radius": 0.03, "threshold": 0.55},
        {"type": "vignette", "blend": "multiply", "opacity": 0.5, "amount": 0.6}]}

The blend modes and compositing are ported from mock-photoshop
(core/src/blend.cpp): premultiplied RGBA, and a mode only acts where both
layers have coverage. Everything here works on float32 RGB in [0, 1].
"""
import argparse
import json
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:             # stills still work without OpenCV (blur falls back to scipy)
    cv2 = None

HERE = Path(__file__).parent
STACK_DIR = HERE / 'stacks'
STACK_FORMAT = 'layerstack-1'


# --------------------------------------------------------------------------
# Blend modes. Each takes straight (unpremultiplied) values in [0, 1]:
# b is the backdrop, s the source (the layer being drawn).
# --------------------------------------------------------------------------
def _multiply(b, s):
    return b * s


def _screen(b, s):
    return b + s - b * s


def _overlay(b, s):
    # = where(b <= .5, 2bs, 1 - 2(1-b)(1-s)), rewritten without branches (much faster on big arrays)
    return b + (2 * s - 1) * np.minimum(b, 1 - b)


def _hard_light(b, s):
    return _overlay(s, b)


def _soft_light(b, s):
    # = where(s <= .5, 2bs + b^2(1-2s), 2b(1-s) + sqrt(b)(2s-1)), rearranged so each branch is one term
    return b + (2 * s - 1) * np.where(s <= .5, b - b * b, np.sqrt(b) - b)


def _color_dodge(b, s):
    with np.errstate(divide='ignore', invalid='ignore'):
        out = np.minimum(1, b / (1 - s))
    return np.where(b <= 0, 0, np.where(s >= 1, 1, out))


def _color_burn(b, s):
    with np.errstate(divide='ignore', invalid='ignore'):
        out = 1 - np.minimum(1, (1 - b) / s)
    return np.where(b >= 1, 1, np.where(s <= 0, 0, out))


MODES = {                       # Photoshop's menu order
    'normal': None,
    'multiply': _multiply,
    'screen': _screen,
    'overlay': _overlay,
    'soft_light': _soft_light,
    'hard_light': _hard_light,
    'color_dodge': _color_dodge,
    'color_burn': _color_burn,
    'darken': np.minimum,
    'lighten': np.maximum,
    'difference': lambda b, s: np.abs(b - s),
}


def mode_key(name):
    """'Soft Light', 'soft-light' or 'soft_light' -> 'soft_light'."""
    key = name.strip().lower().replace(' ', '_').replace('-', '_').replace('colour', 'color')
    if key not in MODES:
        raise ValueError(f'unknown blend mode {name!r}; have: {", ".join(MODES)}')
    return key


def premultiply(rgb, alpha):
    """Straight RGB (..., 3) and alpha (...) -> premultiplied RGBA (..., 4)."""
    alpha = np.asarray(alpha, dtype='float32')
    return np.concatenate([rgb * alpha[..., None], alpha[..., None]], axis=-1)


def unpremultiply(p):
    """Premultiplied RGBA -> (straight RGB, alpha). Zero alpha gives black."""
    a = p[..., 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        rgb = np.where(a[..., None] > 0, p[..., :3] / a[..., None], 0)
    return rgb, a


def blend(mode, dst, src):
    """Composite premultiplied src onto premultiplied dst (both (..., 4)).

    Opacity and masks are applied to src beforehand. Source alone where the
    backdrop is clear, backdrop alone where the source is clear, and the mode's
    function where they overlap. Where either alpha is 0 this reduces exactly
    to Normal, so no special case is needed (blend.cpp has one only to skip work).
    """
    mix = MODES[mode_key(mode)]
    sa, da = src[..., 3:], dst[..., 3:]
    if mix is None:
        return src + dst * (1 - sa)
    both = sa * da
    with np.errstate(divide='ignore', invalid='ignore'):
        b = np.where(da > 0, np.minimum(dst[..., :3] / da, 1), 0)
        c = np.where(sa > 0, np.minimum(src[..., :3] / sa, 1), 0)
    rgb = src[..., :3] * (1 - da) + dst[..., :3] * (1 - sa) + both * mix(b, c)
    return np.concatenate([rgb, sa + da - both], axis=-1).astype(src.dtype, copy=False)


def blend_opaque(mode, base, colour, cover):
    """blend() for an opaque backdrop, on straight RGB: the case for a photo or webcam frame.

    With dst alpha 1, blend() reduces to base + cover * (mix(base, colour) - base)
    and stays opaque, so there is nothing to premultiply or divide (about 10x faster).
    cover is the layer's alpha times its opacity: a number or an (H, W) array.
    """
    mix = MODES[mode_key(mode)]
    out = np.array(np.broadcast_to(colour, base.shape), dtype='float32') if mix is None \
        else mix(base, colour).astype('float32', copy=False)
    out -= base
    out *= cover[..., None] if np.ndim(cover) else np.float32(cover)
    out += base
    return out


# --------------------------------------------------------------------------
# Layer sources: each makes (straight RGB, alpha or None) the size of the image
# --------------------------------------------------------------------------
def _color(c):
    """'#ffaa00', [255, 170, 0] or [1, .67, 0] -> float RGB in [0, 1]."""
    if isinstance(c, str):
        c = c.lstrip('#')
        return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype='float32') / 255
    c = np.asarray(c, dtype='float32')
    return c / 255 if c.max() > 1 else c


def _blur(img, sigma):
    """Gaussian blur with sigma in pixels. Large blurs are done on a shrunk copy (fast enough for video)."""
    if sigma <= .3:
        return img
    if cv2 is None:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(img, (sigma, sigma, 0)[:img.ndim])
    h, w = img.shape[:2]
    k = max(1., sigma / 3)
    if k > 1.5:
        small = cv2.resize(img, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / k)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), sigma)


def _resize(img, w, h):
    if cv2 is not None:
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    from PIL import Image
    chans = [np.asarray(Image.fromarray(img[..., i]).resize((w, h), Image.BILINEAR)) for i in range(img.shape[-1])]
    return np.stack(chans, -1)


def _coords(h, w):
    """Pixel centres as (x, y) in [-1, 1] across the short edge's scale (so circles stay round)."""
    s = min(h, w) / 2
    y = (np.arange(h, dtype='float32') + .5 - h / 2) / s
    x = (np.arange(w, dtype='float32') + .5 - w / 2) / s
    return x[None, :], y[:, None]


def src_glow(img, layer, cache):
    """Bright parts of the image below, blurred. Use with screen / lighten / soft light."""
    t = float(layer.get('threshold', .5))
    sigma = float(layer.get('radius', .03)) * max(img.shape[:2])
    h, w = img.shape[:2]
    k = max(1., sigma / 3)                       # threshold and blur a shrunk copy, then scale up
    small = img if k < 1.5 or cv2 is None else \
        cv2.resize(img, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA)
    bright = np.clip((small - t) / max(1 - t, 1e-3), 0, 1) if t > 0 else small
    out = _blur(np.ascontiguousarray(bright, dtype='float32'), sigma * small.shape[1] / w)
    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    k = float(layer.get('intensity', 1.))
    return (np.clip(out * k, 0, 1) if k > 1 else out * k), None


def src_blur(img, layer, cache):
    """The image below, blurred (radius as a fraction of the long edge). Normal at low opacity: soft focus."""
    return _blur(np.ascontiguousarray(img, dtype='float32'), float(layer.get('radius', .01)) * max(img.shape[:2])), None


def src_mono(img, layer, cache):
    """The image below in black and white (Rec. 709 luma). Normal at partial opacity: desaturate."""
    return (img @ np.array([.2126, .7152, .0722], 'float32'))[..., None], None


def src_grain(img, layer, cache):
    """Film grain: noise around mid grey (which overlay / soft light leave unchanged). New grain every call."""
    h, w = img.shape[:2]
    size = max(1., float(layer.get('size', 1.5)))
    gh, gw = max(1, round(h / size)), max(1, round(w / size))
    rng = cache.setdefault('rng', np.random.default_rng(layer.get('seed')))
    chans = 1 if layer.get('mono', True) else 3
    noise = rng.standard_normal((gh, gw, chans), dtype='float32') * float(layer.get('amount', .12))
    if (gh, gw) != (h, w):
        noise = _resize(noise, w, h).reshape(h, w, chans)
    noise += .5
    return np.clip(noise, 0, 1, out=noise), None


def src_vignette(img, layer, cache):
    """White in the middle fading to `color` (default black) at the edges. Use with multiply."""
    h, w = img.shape[:2]
    key = ('vignette', h, w)
    if key not in cache:
        x, y = _coords(h, w)
        r = np.sqrt(x * x + y * y) / float(np.hypot(w / min(h, w), h / min(h, w)))   # 1 at the corners
        inner, soft = float(layer.get('radius', .55)), max(float(layer.get('softness', .45)), 1e-3)
        t = np.clip((r - inner) / soft, 0, 1)
        t = t * t * (3 - 2 * t) * float(layer.get('amount', .6))                # smoothstep
        edge = _color(layer.get('color', [0, 0, 0]))
        cache[key] = np.clip((1 - t[..., None]) + t[..., None] * edge, 0, 1).astype('float32')
    return cache[key], None


def src_solid(img, layer, cache):
    """One colour everywhere (a photo filter / colour wash)."""
    return np.clip(_color(layer.get('color', '#ff9900')), 0, 1), None


def src_gradient(img, layer, cache):
    """Linear gradient through `colors` along `angle` (degrees; 90 = top to bottom)."""
    h, w = img.shape[:2]
    key = ('gradient', h, w)
    if key not in cache:
        x, y = _coords(h, w)
        a = np.deg2rad(float(layer.get('angle', 90)))
        d = x * np.cos(a) + y * np.sin(a)
        t = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
        cols = np.stack([_color(c) for c in layer.get('colors', ['#ff7e5f', '#6a3093'])])
        stops = np.linspace(0, 1, len(cols))
        cache[key] = np.stack([np.interp(t, stops, cols[:, i]) for i in range(3)], -1).astype('float32')
    return cache[key], None


def src_image(img, layer, cache):
    """A texture image (light leak, paper, dust...) scaled to cover the frame. PNG alpha is kept."""
    h, w = img.shape[:2]
    key = ('image', h, w)
    if key not in cache and 'rgba' in layer:          # an image already loaded (bundle.py)
        src = np.asarray(layer['rgba'], 'float32')
        sh, sw = src.shape[:2]
        s = max(w / sw, h / sh)                          # cover the frame, centred
        big = _resize(src, max(w, round(sw * s)), max(h, round(sh * s)))
        y0, x0 = (big.shape[0] - h) // 2, (big.shape[1] - w) // 2
        crop = big[y0:y0 + h, x0:x0 + w]
        cache[key] = (crop[..., :3], crop[..., 3])
    if key not in cache:
        from PIL import Image, ImageOps
        path = Path(layer['path'])
        if not path.is_absolute():
            path = HERE / path
        with Image.open(path) as im:
            im = ImageOps.fit(im.convert('RGBA'), (w, h), Image.LANCZOS)
            rgba = np.asarray(im, dtype='float32') / 255
        cache[key] = (rgba[..., :3], rgba[..., 3])
    return cache[key]


def src_paint(img, layer, cache):
    raise RuntimeError('paint layers are drawn by Stack (they need the face)')   # listed for validation


SOURCES = {
    'glow': src_glow,
    'blur': src_blur,
    'mono': src_mono,
    'grain': src_grain,
    'vignette': src_vignette,
    'solid': src_solid,
    'gradient': src_gradient,
    'image': src_image,
    'paint': src_paint,
}


# --------------------------------------------------------------------------
# Stacks
# --------------------------------------------------------------------------
def check_stack(stack):
    """Validate a stack dict in place (raises ValueError) and fill defaults."""
    if stack.get('format', STACK_FORMAT) != STACK_FORMAT:
        raise ValueError(f"not a {STACK_FORMAT} stack: format {stack.get('format')!r}")
    stack.setdefault('name', 'stack')
    for i, layer in enumerate(stack.setdefault('layers', [])):
        if layer.get('type') not in SOURCES:
            raise ValueError(f"layer {i}: unknown type {layer.get('type')!r}; have: {', '.join(SOURCES)}")
        layer['blend'] = mode_key(layer.get('blend', 'normal'))
        layer.setdefault('opacity', 1.)
        layer.setdefault('visible', True)
        if layer['type'] == 'paint':
            if layer.get('mask') is not None:
                raise ValueError(f'layer {i}: paint layers are already on the face; they take no mask')
            if 'path' not in layer and 'texture' not in layer:
                raise ValueError(f'layer {i}: paint layer needs "path" (an RGBA PNG made in camera.py)')
        if layer.get('mask') is not None:
            import facemask                         # needs mediapipe: only imported for masked stacks
            try:
                layer['mask'] = facemask.parse(layer['mask'])
            except ValueError as e:
                raise ValueError(f'layer {i}: {e}') from None
    return stack


def load_stack(path):
    with open(path) as f:
        stack = json.load(f)
    stack.setdefault('name', Path(path).stem)
    return check_stack(stack)


def save_stack(stack, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump({'format': STACK_FORMAT, **check_stack(dict(stack))}, f, indent=2)


def list_stacks(folder=STACK_DIR):
    return [load_stack(p) for p in sorted(Path(folder).glob('*.json'))]


CURVE_N = 4096


def blend_curves(mode, colour, opacity):
    """A constant-colour layer is a per-channel function of the backdrop: tabulate it -> (3, CURVE_N)."""
    grid = np.repeat(np.linspace(0, 1, CURVE_N, dtype='float32')[:, None], 3, axis=1)
    return blend_opaque(mode, grid, np.asarray(colour, 'float32'), opacity).T.copy()


def apply_curves(rgb, curves):
    """Per-channel table lookup, linearly interpolated (cv2.remap: ~4 ms at 720p, numpy gather ~18 ms)."""
    x = rgb * np.float32(CURVE_N - 1)
    if cv2 is None:
        idx = np.clip(x + .5, 0, CURVE_N - 1).astype(np.int32)
        idx += np.arange(3, dtype=np.int32) * CURVE_N
        return curves.ravel()[idx]
    zero = np.zeros(rgb.shape[:2], 'float32')
    return cv2.merge([cv2.remap(np.ascontiguousarray(curves[c][None]), xc, zero, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE) for c, xc in enumerate(cv2.split(x))])


class Stack:
    """A loaded stack plus per-layer caches (vignettes, gradients and textures are made once per frame size)."""

    def __init__(self, stack, opacity=1.):
        self.stack = check_stack(stack)
        self.opacity = opacity                  # master opacity of the whole stack
        self.caches = [{} for _ in self.stack['layers']]

    @property
    def name(self):
        return self.stack['name']

    @property
    def needs_face(self):
        return any(layer.get('mask') is not None or layer['type'] == 'paint' for layer in self.stack['layers'])

    def __call__(self, rgb, face=None):
        """Float RGB (H, W, 3) in [0, 1] -> float RGB with every visible layer composited on top.

        face: (478, 2) face mesh landmark pixels in this image, for layers with a face mask. Without
        a face, masked layers are skipped (inverted ones, such as background, cover the whole image).
        """
        base = np.clip(np.asarray(rgb, dtype='float32'), 0, 1)
        if self.opacity <= 0:
            return base
        out = base                                  # stays opaque, so straight RGB throughout
        masks = {}                                  # face masks made this call, shared by layers
        for layer, cache in zip(self.stack['layers'], self.caches):
            opacity = float(np.clip(layer['opacity'], 0, 1)) * self.opacity
            if not layer['visible'] or opacity <= 0:
                continue
            if layer['type'] == 'paint':
                out = self._paint(out, layer, cache, opacity, face)
                continue
            if layer.get('mask') is not None:
                out = self._masked(out, layer, cache, opacity, face, masks)
                continue
            colour, alpha = SOURCES[layer['type']](out, layer, cache)     # each source returns [0, 1]
            if np.ndim(colour) == 1 and alpha is None:                      # one colour: a curve per channel
                out = apply_curves(out, blend_curves(layer['blend'], colour, opacity))
                continue
            cover = opacity if alpha is None else alpha * opacity
            out = blend_opaque(layer['blend'], out, colour, cover)          # stays in [0, 1]: no clip needed
        return np.clip(out, 0, 1, out=out) if out is not base else out

    @staticmethod
    def _masked(out, layer, cache, opacity, face, masks):
        """Blend a face-masked layer, only inside the mask's bounding box. Writes into out."""
        import facemask
        if face is None:
            if not layer['mask']['invert']:
                return out
            m, box = None, (slice(None), slice(None))
        else:
            key = json.dumps(layer['mask'], sort_keys=True)
            if key not in masks:
                masks[key] = facemask.face_mask(out.shape, face, layer['mask'])
            m, box = masks[key]
            if m.size == 0:
                return out
        colour, alpha = SOURCES[layer['type']](out, layer, cache)
        if np.ndim(colour) == 3:
            colour = colour[box]
        cover = np.float32(opacity) if m is None else m * np.float32(opacity)
        if alpha is not None:
            cover = cover * alpha[box]
        out[box] = blend_opaque(layer['blend'], out[box], colour, cover)
        return out

    @staticmethod
    def _paint(out, layer, cache, opacity, face):
        """Warp a face paint texture onto the face and blend it there. Writes into out."""
        import facepaint
        if face is None:
            return out
        tex = layer.get('texture')                      # a live texture (camera.py), else the file
        if tex is None:
            if 'texture' not in cache:
                cache['texture'] = facepaint.load_texture(layer['path'])
            tex = cache['texture']
        r = facepaint.render(tex, face, out.shape)
        if r is None:
            return out
        colour, alpha, box = r
        out[box] = blend_opaque(layer['blend'], out[box], colour, alpha * np.float32(opacity))
        return out

    def bgr(self, bgr, face=None):
        """uint8 BGR frame (OpenCV) -> uint8 BGR frame."""
        if cv2 is None:
            rgb = self(bgr[..., ::-1].astype('float32') / 255, face)
            return np.ascontiguousarray(np.uint8(rgb[..., ::-1] * 255 + .5))
        rgb = self(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype('float32') * np.float32(1 / 255), face)
        rgb *= 255
        rgb += .5
        return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)


def main():
    import photofilter as pf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stack', help='stack .json (see stacks/)')
    ap.add_argument('photos', nargs='+')
    ap.add_argument('--opacity', type=float, default=1., help='master opacity of the whole stack (default 1)')
    ap.add_argument('--max-edge', type=int, default=0, help='resize output long edge (0 = full size)')
    ap.add_argument('-o', '--outdir', default=str(HERE / 'out'))
    args = ap.parse_args()
    stack = Stack(load_stack(args.stack), args.opacity)
    tracker = None
    if stack.needs_face:
        import facemesh as fm
        tracker = fm.FaceTracker(video=False)
    for p in args.photos:
        dst = Path(args.outdir) / f'{Path(p).stem}_{stack.name}.jpg'
        img = pf.load_image(p, args.max_edge)
        face = None
        if tracker is not None:
            face = tracker(np.ascontiguousarray(np.uint8(img[..., ::-1] * 255 + .5)))
            if face is None:
                print(f'{p}: no face found, face-masked layers skipped')
        pf.save_image(stack(img, face), dst)
        print(f'{p} -> {dst}')


if __name__ == '__main__':
    main()
