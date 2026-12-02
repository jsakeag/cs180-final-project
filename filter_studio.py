#!/usr/bin/env python3
"""
Filter Studio: a simple filter and LUT maker for beginners.

How to run:
    1. Install the two helper packages (one time only):
           pip3 install numpy pillow
       (optional, for the most accurate "Match a photo" results: pip3 install scipy)
    2. Start the app:
           python3 filter_studio.py

What you can do:
    * Open a photo (or play with the built-in sample image)
    * "Match a photo": pick any picture whose colors/mood you like and copy its look
    * Start from a preset, then drag the sliders until you like it
    * Hold "Compare" to see the original
    * Save the edited photo
    * Export a .cube LUT to use in Lightroom, Photoshop, Premiere,
      DaVinci Resolve, Final Cut, CapCut, VN, FFmpeg and more
    * Save your settings as a "recipe" (.json) to load again later.
      The CS180 looks in the looks/ folder load too.

"Match a photo" uses the reference-matching engine from the CS180 project
(match_photo.py, kept in this folder) when scipy is installed. Otherwise it uses a built-in copy of the same method (straight-line
curves instead of smooth PCHIP curves, so results are very close but not identical).
"""

import colorsys
import importlib
import json
import os
import sys

try:
    import numpy as np
    from PIL import Image, ImageOps
except ImportError:
    print("Filter Studio needs two packages. Install them with:\n\n    pip3 install numpy pillow\n")
    sys.exit(1)


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

DEFAULTS = {
    "match_amt": 85, "match_light": 85, "match_color": 80,
    "exposure": 0, "contrast": 0, "fade": 0,
    "warmth": 0, "tint": 0, "saturation": 0,
    "shadow_hue": 200, "shadow_amt": 0,
    "highlight_hue": 40, "highlight_amt": 0,
    "grain": 0, "vignette": 0,
    "strength": 100,
}

# (section, [(key, label, min, max, hint), ...])
SLIDERS = [
    ("Light", [
        ("exposure", "Brightness", -100, 100, "Makes the whole photo brighter or darker."),
        ("contrast", "Contrast", -100, 100, "Right = punchier. Left = softer and flatter."),
        ("fade", "Fade", 0, 100, "Lifts the blacks to grey for a matte, film-like look."),
    ]),
    ("Color", [
        ("warmth", "Warmth", -100, 100, "Right = golden/orange. Left = cool/blue."),
        ("tint", "Tint", -100, 100, "Right = pink/magenta. Left = green."),
        ("saturation", "Saturation", -100, 100, "How colorful. All the way left = black & white."),
    ]),
    ("Color grading", [
        ("shadow_hue", "Shadow color", 0, 360, "Pick a color for the DARK parts of the photo."),
        ("shadow_amt", "Shadow amount", 0, 100, "How strongly to tint the dark parts."),
        ("highlight_hue", "Highlight color", 0, 360, "Pick a color for the BRIGHT parts of the photo."),
        ("highlight_amt", "Highlight amount", 0, 100, "How strongly to tint the bright parts."),
    ]),
    ("Texture", [
        ("grain", "Film grain", 0, 100, "Adds film-like noise. (Not included in LUT exports.)"),
        ("vignette", "Vignette", 0, 100, "Darkens the corners. (Not included in LUT exports.)"),
    ]),
    ("Overall", [
        ("strength", "Filter strength", 0, 100, "Mixes your whole filter with the original photo."),
    ]),
]

MATCH_SLIDERS = [
    ("match_amt", "Look amount", 0, 100, "How much of the reference photo's look to copy."),
    ("match_light", "Copy light", 0, 100, "Copy the reference's brightness and contrast."),
    ("match_color", "Copy colors", 0, 100, "Copy the reference's colors and tints."),
]

HUE_KEYS = {"shadow_hue", "highlight_hue"}


def _preset(**changes):
    p = dict(DEFAULTS)
    p.update(changes)
    return p


PRESETS = {
    "Original": _preset(),
    "Faded Film": _preset(contrast=15, fade=35, warmth=10, saturation=-15,
                          shadow_hue=190, shadow_amt=30, highlight_hue=35,
                          highlight_amt=25, grain=30, vignette=20),
    "Golden Hour": _preset(exposure=5, contrast=10, warmth=45, tint=8, saturation=10,
                           highlight_hue=40, highlight_amt=40, vignette=25),
    "Moody Teal": _preset(exposure=-10, contrast=30, fade=10, warmth=-10, saturation=-25,
                          shadow_hue=185, shadow_amt=55, highlight_hue=30,
                          highlight_amt=30, vignette=40),
    "Clean & Bright": _preset(exposure=15, contrast=-10, fade=8, warmth=5,
                              saturation=-5, highlight_hue=50, highlight_amt=10),
    "Vintage 70s": _preset(contrast=5, fade=30, warmth=35, tint=10, saturation=-20,
                           shadow_hue=140, shadow_amt=30, highlight_hue=45,
                           highlight_amt=35, grain=40, vignette=35),
    "Cool Winter": _preset(exposure=8, contrast=5, warmth=-35, saturation=-15, fade=10,
                           shadow_hue=220, shadow_amt=25, highlight_hue=200,
                           highlight_amt=15),
    "Black & White Matte": _preset(saturation=-100, contrast=25, fade=20,
                                   grain=35, vignette=30),
}


# --------------------------------------------------------------------------
# The filter math (works on float RGB values from 0 to 1)
# --------------------------------------------------------------------------

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def hue_to_rgb(hue):
    return np.array(colorsys.hsv_to_rgb((hue % 360) / 360.0, 1.0, 1.0), dtype=np.float32)


def apply_color(x, p):
    """The slider color changes. Works on an image (H, W, 3) or colors (N, 3)."""
    x = x.astype(np.float32, copy=True)

    # Brightness: up to +/- 2 stops
    x *= 2.0 ** (p["exposure"] / 50.0)
    x = np.clip(x, 0, 1)

    # Contrast: S-curve for more, flatten toward grey for less
    c = p["contrast"] / 100.0
    if c > 0:
        s_curve = x * x * (3 - 2 * x)
        x = x + (s_curve - x) * c
    elif c < 0:
        x = 0.5 + (x - 0.5) * (1 + c * 0.7)

    # Warmth (orange <-> blue) and tint (magenta <-> green)
    w = p["warmth"] / 100.0 * 0.12
    x[..., 0] += w
    x[..., 2] -= w
    t = p["tint"] / 100.0 * 0.10
    x[..., 1] -= t
    x[..., 0] += t / 2
    x[..., 2] += t / 2

    # Saturation
    lum = (x @ LUMA)[..., None]
    x = lum + (x - lum) * (1 + p["saturation"] / 100.0)

    # Split toning: one color in the shadows, another in the highlights.
    # The tint colors are made brightness-neutral so they only shift hue.
    lum = np.clip((x @ LUMA)[..., None], 0, 1)
    for hue_key, amt_key, weight in (
        ("shadow_hue", "shadow_amt", (1 - lum) ** 2),
        ("highlight_hue", "highlight_amt", lum ** 2),
    ):
        amt = p[amt_key] / 100.0 * 0.35
        if amt:
            col = hue_to_rgb(p[hue_key])
            col = col - col @ LUMA
            x = x + amt * weight * col

    # Fade: lift the blacks for a matte look
    f = p["fade"] / 100.0 * 0.30
    x = f + np.clip(x, 0, 1) * (1 - f)
    return np.clip(x, 0, 1)


def grade(x, p, match=None):
    """Every per-pixel step: matched look -> sliders -> overall strength.
    match = (matcher, fitted_model) or None. This is what a LUT can hold."""
    orig = x.astype(np.float32)
    y = orig
    if match is not None and match[1] is not None and p["match_amt"]:
        matcher, model = match
        looked = matcher.apply(y, model, p["match_light"] / 100.0, p["match_color"] / 100.0)
        y = np.clip(y + (p["match_amt"] / 100.0) * (looked - y), 0, 1)
    y = apply_color(y, p)
    return orig + (y - orig) * (p["strength"] / 100.0)


def apply_effects(x, p):
    """Effects that depend on where a pixel is (cannot go into a LUT)."""
    h, w = x.shape[:2]

    v = p["vignette"] / 100.0
    if v:
        yy = ((np.arange(h, dtype=np.float32) - h / 2) / (h / 2))[:, None]
        xx = ((np.arange(w, dtype=np.float32) - w / 2) / (w / 2))[None, :]
        d = np.sqrt(xx ** 2 + yy ** 2)
        mask = 1 - v * 0.6 * np.clip((d - 0.35) / 0.85, 0, 1) ** 1.5
        x = x * mask[..., None]

    g = p["grain"] / 100.0
    if g:
        # Grain size scales with the image so the preview matches the saved photo
        scale = max(1.0, max(h, w) / 900.0)
        sw, sh = max(2, int(w / scale)), max(2, int(h / scale))
        rng = np.random.default_rng(7)
        small = rng.normal(0, 1, (sh, sw)).astype(np.float32)
        noise = np.asarray(Image.fromarray(small, mode="F").resize((w, h), Image.BILINEAR))
        lum = x @ LUMA
        midtones = np.clip(1 - np.abs(lum - 0.5) * 1.4, 0.3, 1)
        x = x + (noise * g * 0.10 * midtones)[..., None]

    return np.clip(x, 0, 1)


def render(img_uint8, p, match=None, chunk=512):
    """Full render. Per-pixel steps run in strips so big photos don't use too much memory."""
    h = img_uint8.shape[0]
    out = np.empty(img_uint8.shape, dtype=np.float32)
    for y0 in range(0, h, chunk):
        out[y0:y0 + chunk] = grade(img_uint8[y0:y0 + chunk].astype(np.float32) / 255.0, p, match)
    out = apply_effects(np.clip(out, 0, 1), p)
    return (out * 255 + 0.5).astype(np.uint8)


def export_cube(path, p, match=None, size=33):
    """Write a standard .cube 3D LUT containing the per-pixel part of the filter."""
    steps = np.linspace(0, 1, size, dtype=np.float32)
    b, g, r = np.meshgrid(steps, steps, steps, indexing="ij")  # red changes fastest
    grid = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    out = np.clip(grade(grid, p, match), 0, 1)
    title = os.path.splitext(os.path.basename(path))[0]
    with open(path, "w") as fh:
        fh.write(f'TITLE "{title}"\n')
        fh.write("# Made with Filter Studio\n")
        fh.write(f"LUT_3D_SIZE {size}\n")
        fh.write("DOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n")
        fh.writelines(f"{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}\n" for c in out)


def make_sample_image(w=900, h=600):
    """A colorful test image: rainbow across, light to dark down, grey ramp at the bottom."""
    top_h = int(h * 0.8)
    hue = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (top_h, 1))
    sat = np.full((top_h, w), 150, dtype=np.uint8)
    val = np.tile(np.linspace(255, 40, top_h, dtype=np.uint8)[:, None], (1, w))
    top = Image.merge("HSV", [Image.fromarray(c) for c in (hue, sat, val)]).convert("RGB")
    ramp = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h - top_h, 1))
    bottom = np.stack([ramp] * 3, axis=-1)
    return np.vstack([np.asarray(top), bottom])


# --------------------------------------------------------------------------
# "Match a photo": copy the look of a reference picture
# --------------------------------------------------------------------------
#
# Same method as match_photo.py, the CS180 project's engine (from the "Reference Lab
# RAW Style Matching" notebook):
#   1. light curve: match 25 brightness quantiles of the photo to the reference
#   2. RGB curves: match each color channel's quantiles (color part only)
#   3. zone offsets: mean color difference in 5 tonal zones (blacks..whites)
# A reference is stored only as its statistics, so it works on any photo:
# the curves are refitted to whichever photo you're editing.

_QS = np.linspace(.01, .99, 25)
_GRID = np.linspace(0, 1, 1024, dtype=np.float32)
_CENTERS = np.linspace(0, 1, 5, dtype=np.float32)
_FIT_EDGE = 1280
_SAMPLES = 40000


def _light(x):
    return x @ LUMA


def _zone_weights(y):
    z = np.maximum(1 - np.abs(y[..., None] - _CENTERS) / .25, 0)
    return z / np.maximum(z.sum(-1, keepdims=True), 1e-8)


def _sample_pixels(x, n=_SAMPLES):
    flat = x.reshape(-1, 3)
    if len(flat) > n:
        flat = flat[np.random.default_rng(41).choice(len(flat), n, replace=False)]
    return flat


def _downsize(img, edge=_FIT_EDGE):
    img = img.copy()
    img.thumbnail((edge, edge), Image.LANCZOS)
    return img


class BuiltinMatcher:
    """Numpy-only copy of match_photo.py's global matching (no scipy needed)."""
    name = "built-in matcher"

    def load_reference(self, path):
        img = _downsize(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
        return np.asarray(img, dtype=np.float32) / 255.0

    def reference_stats(self, ref):
        b = _sample_pixels(ref)
        zb = _zone_weights(_light(b))
        wsum = zb.sum(0)
        means = (zb.T @ b) / np.maximum(wsum, 1)[:, None]
        return {"light_q": np.quantile(_light(b), _QS).tolist(),
                "rgb_q": [np.quantile(b[:, c], _QS).tolist() for c in range(3)],
                "zone_mean": means.tolist(),
                "zone_weight": wsum.tolist()}

    @staticmethod
    def _curve(xa, yb, max_shift, flat=False):
        ux, inv = np.unique(xa, return_inverse=True)
        uy = np.bincount(inv, weights=yb) / np.bincount(inv)
        if len(ux) < 3 or flat:
            return _GRID.copy()
        inside = (ux > 1e-5) & (ux < 1 - 1e-5)
        xx = np.r_[0, ux[inside], 1]
        yy = np.r_[0, uy[inside], 1]
        lut = np.interp(_GRID, xx, np.maximum.accumulate(yy))
        lut = np.clip(lut, _GRID - max_shift, _GRID + max_shift)
        return np.clip(.15 * _GRID + .85 * lut, 0, 1).astype(np.float32)

    @staticmethod
    def _apply_light(x, lut):
        y = _light(x)
        return x + (np.interp(y, _GRID, lut).astype(np.float32) - y)[..., None]

    def fit(self, photo, stats):
        small = np.asarray(_downsize(Image.fromarray((np.clip(photo, 0, 1) * 255).astype(np.uint8))),
                           dtype=np.float32) / 255.0
        a = _sample_pixels(small)
        ya = _light(a)
        lum = self._curve(np.quantile(ya, _QS), np.asarray(stats["light_q"]), .30, np.ptp(ya) < 1e-4)
        at = self._apply_light(a, lum)
        curves = []
        for c in range(3):
            ac = np.clip(at[:, c], 0, 1)
            curves.append(self._curve(np.quantile(ac, _QS), np.asarray(stats["rgb_q"][c]), .18,
                                      np.ptp(ac) < 1e-4))
        za = _zone_weights(np.clip(_light(at), 0, 1))
        offsets = []
        for k in range(5):
            wa = za[:, k]
            ma = (at * wa[:, None]).sum(0) / max(wa.sum(), 1)
            d = np.clip(np.asarray(stats["zone_mean"][k]) - ma, -.15, .15)
            d -= _light(d)
            reliability = min(1, wa.sum() / 200, stats["zone_weight"][k] / 200)
            offsets.append(d * reliability)
        return {"light": lum, "rgb": np.stack(curves), "zones": np.asarray(offsets, dtype=np.float32)}

    def apply(self, x, model, tone=1.0, color=1.0):
        base = self._apply_light(x, model["light"])
        base = x + tone * (base - x)
        curved = np.stack([np.interp(np.clip(base[..., c], 0, 1), _GRID, model["rgb"][c])
                           for c in range(3)], -1).astype(np.float32)
        delta = curved - base
        delta -= _light(delta)[..., None]
        offsets = _zone_weights(np.clip(_light(base), 0, 1)) @ model["zones"]
        return base + color * (.65 * delta + .35 * offsets)


class ProjectMatcher(BuiltinMatcher):
    """Uses match_photo.py (the CS180 project's engine) (exact notebook results, RAW support)."""
    name = "CS180 project engine (match_photo.py)"

    def __init__(self, pf):
        self.pf = pf

    def load_reference(self, path):
        return self.pf.load_image(path, self.pf.FIT_LONG_EDGE, raw_half=True)

    def reference_stats(self, ref):
        return self.pf.reference_stats(self.pf.sample_pixels(ref))

    def fit(self, photo, stats):
        pf = self.pf
        return pf.fit_model(pf.sample_pixels(pf.downsize(photo.astype(np.float32), pf.FIT_LONG_EDGE)), stats)

    def apply(self, x, model, tone=1.0, color=1.0):
        return self.pf.apply_model(x.astype(np.float32), model, tone, color)


def project_filters_dir():
    """The folder holding match_photo.py and looks/ (the folder this file is in)."""
    here = os.path.dirname(os.path.abspath(__file__))
    return here if os.path.isfile(os.path.join(here, "match_photo.py")) else None


def get_matcher():
    d = project_filters_dir()
    if d:
        try:
            if d not in sys.path:
                sys.path.insert(0, d)
            return ProjectMatcher(importlib.import_module("match_photo"))
        except Exception:     # usually scipy not installed
            pass
    return BuiltinMatcher()


def recipe_from_project_look(look):
    """Turn a CS180 looks/*.json filter into Filter Studio settings + reference stats.
    Only the main controls carry over (not HSL, zones, regions, clarity or texture)."""
    c = look.get("controls", {})
    settings = dict(DEFAULTS)
    settings.update(
        match_amt=round(100 * c.get("strength", .85)),
        match_light=round(100 * c.get("tone", .85)),
        match_color=round(100 * c.get("color", .80)),
        exposure=max(-100, min(100, round(50 * c.get("exposure", 0)))),
        warmth=max(-100, min(100, round(100 * c.get("temperature", 0)))),
        tint=max(-100, min(100, round(100 * c.get("tint", 0)))),
        contrast=max(-100, min(100, round(200 * c.get("contrast", 0)))),
        saturation=max(-100, min(100, round(100 * (c.get("saturation", 1) - 1)))),
    )
    return settings, look["stats"]["global"], look.get("name", "look")




# --------------------------------------------------------------------------
# The app window
# --------------------------------------------------------------------------

THEME = dict(bg="#121316", panel="#1a1b1f", card="#222329", line="#2f3038",
             text="#ececf0", muted="#9a9ca6", faint="#5c5e68",
             accent="#f0a640", accent_hi="#ffbb5e", ink="#1d1405")
SIDEBAR_W = 350
THUMB = 84
PREVIEW_CAP = 1600
MATCH_KEYS = [k for k, *_ in MATCH_SLIDERS]
RANGES = {k: (lo, hi) for _, items in SLIDERS for k, _l, lo, hi, _h in items}
RANGES.update({k: (lo, hi) for k, _l, lo, hi, _h in MATCH_SLIDERS})
PERCENT_KEYS = {"strength", *MATCH_KEYS}
DEFAULT_HINT = ("Tip: hold Space (or Compare) to see the original  ·  "
                "double-click a slider's name to reset it  ·  click a preset to start")


def _hex(rgb):
    r, g, b = (np.clip(rgb, 0, 1) * 255).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


class HueBar:
    """A rainbow strip you click or drag on to pick a color."""
    H = 14

    def __init__(self, app, parent, var, bg):
        self.app, self.var = app, var
        self.c = app.tk.Canvas(parent, height=self.H, bg=bg, highlightthickness=0, cursor="hand2")
        self.c.bind("<Configure>", lambda e: self.draw())
        self.c.bind("<Button-1>", self._pick)
        self.c.bind("<B1-Motion>", self._pick)
        self._img = None
        self._w = 0

    def pack(self, **kw):
        self.c.pack(**kw)

    def draw(self):
        w = max(2, int(self.c.winfo_width()))
        if w != self._w:
            self._w = w
            hues = np.linspace(0, 1, w, endpoint=False)
            rgb = np.array([colorsys.hsv_to_rgb(h, .7, .95) for h in hues])
            arr = np.repeat((rgb * 255).astype(np.uint8)[None], self.H, axis=0)
            self._img = self.app.ImageTk.PhotoImage(Image.fromarray(arr))
            self.c.delete("all")
            self.c.create_image(0, 0, image=self._img, anchor="nw")
            self.c.create_rectangle(0, 0, 0, 0, outline="white", width=2, tags="marker")
        x = float(self.var.get()) / 360.0 * (w - 1)
        self.c.coords("marker", x - 3, 1, x + 3, self.H - 1)

    def _pick(self, e):
        w = max(1, int(self.c.winfo_width()))
        self.var.set(round(min(max(e.x, 0), w) / w * 360))


class FilterStudio:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import font as tkfont
        from tkinter import ttk
        from PIL import ImageTk

        self.tk, self.ttk, self.ImageTk = tk, ttk, ImageTk
        self.root = root
        self.T = T = THEME
        mac = sys.platform == "darwin"
        self.mod = "Command" if mac else "Control"
        self.acc = "Command-" if mac else "Ctrl+"

        root.title("Filter Studio")
        root.configure(bg=T["bg"])
        root.geometry("1360x880")
        root.minsize(1040, 680)

        family = tkfont.nametofont("TkDefaultFont").actual("family")
        self.f_title = (family, 16, "bold")
        self.f_body = (family, 12)
        self.f_bold = (family, 12, "bold")
        self.f_small = (family, 11)
        self.f_section = (family, 10, "bold")
        self._style()

        # state
        self.matcher = get_matcher()
        self.match_stats = None
        self.match_model = None
        self.match_name = None
        self.ref_thumb_pil = None
        self.source = None              # full-size PIL photo
        self.source_mid = None          # <= PREVIEW_CAP copy for fast resizing
        self.fit_src = None             # <= 1280 float copy for matching
        self.thumb_src = None           # square preset thumbnail source
        self.photo_name = "Sample image"
        self.preview_src = None
        self.preview_out = None
        self._pending = self._resize_pending = self._hist_pending = None
        self._thumbs_pending = self._space_after = self._flash_after = None
        self._comparing = False
        self._restoring = False
        self._last_cmd = {}
        self.history, self.hist_i = [], -1
        self.active_preset = "Original"
        self.preset_tiles, self._thumb_imgs = {}, {}
        self.value_labels, self.hue_bars = {}, {}

        self.vars = {k: tk.DoubleVar(value=v) for k, v in DEFAULTS.items()}
        for k, v in self.vars.items():
            v.trace_add("write", lambda *_a, k=k: self._on_change(k))

        self._build_menu()
        self._build_header()
        self.status = tk.Label(root, text=DEFAULT_HINT, anchor="w", bg=T["bg"], fg=T["muted"],
                               font=self.f_small)
        self.status.pack(side="bottom", fill="x", padx=18, pady=(6, 10))
        body = tk.Frame(root, bg=T["bg"])
        body.pack(fill="both", expand=True, padx=16)
        self._build_sidebar(body)
        self._build_stage(body)
        self._bind_keys()

        self._load_source(Image.fromarray(make_sample_image()), "Sample image")
        self._commit_history()

    # ------------------------------------------------------------------ look
    def _style(self):
        T, s = self.T, self.ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".", background=T["panel"], foreground=T["text"], bordercolor=T["line"],
                    focuscolor=T["card"], font=self.f_body)
        s.configure("TButton", background=T["card"], foreground=T["text"], borderwidth=0,
                    relief="flat", padding=(12, 6), lightcolor=T["card"], darkcolor=T["card"])
        s.map("TButton",
              background=[("disabled", T["panel"]), ("pressed", T["line"]), ("active", T["line"])],
              foreground=[("disabled", T["faint"])])
        s.configure("Accent.TButton", background=T["accent"], foreground=T["ink"], font=self.f_bold,
                    lightcolor=T["accent"], darkcolor=T["accent"])
        s.map("Accent.TButton", background=[("pressed", T["accent"]), ("active", T["accent_hi"])],
              foreground=[("active", T["ink"])])
        s.configure("Small.TButton", padding=(9, 3), font=self.f_small)
        s.configure("TMenubutton", background=T["card"], foreground=T["text"], borderwidth=0,
                    relief="flat", padding=(12, 6), arrowcolor=T["muted"],
                    lightcolor=T["card"], darkcolor=T["card"])
        s.map("TMenubutton", background=[("active", T["line"])])
        s.configure("Horizontal.TScale", background=T["text"], troughcolor=T["line"],
                    bordercolor=T["card"], lightcolor=T["text"], darkcolor=T["text"])
        s.map("Horizontal.TScale",
              background=[("pressed", T["accent"]), ("active", T["accent_hi"])],
              lightcolor=[("pressed", T["accent"]), ("active", T["accent_hi"])],
              darkcolor=[("pressed", T["accent"]), ("active", T["accent_hi"])])
        for orient in ("Vertical", "Horizontal"):
            s.configure(f"{orient}.TScrollbar", background=T["card"], troughcolor=T["panel"],
                        bordercolor=T["panel"], arrowcolor=T["muted"],
                        lightcolor=T["card"], darkcolor=T["card"])

    def _hint(self, widget, text):
        widget.bind("<Enter>", lambda e: self.status.config(text=text, fg=self.T["muted"]), add="+")
        widget.bind("<Leave>", lambda e: self.status.config(text=DEFAULT_HINT, fg=self.T["muted"]), add="+")

    def _flash(self, text, ms=4000):
        self.status.config(text=text, fg=self.T["accent"])
        if self._flash_after:
            self.root.after_cancel(self._flash_after)
        self._flash_after = self.root.after(
            ms, lambda: self.status.config(text=DEFAULT_HINT, fg=self.T["muted"]))

    def _cmd(self, name, fn):
        """Wrap a command so a menu accelerator + key binding can't run it twice."""
        import time

        def run(*_a):
            now = time.monotonic()
            if now - self._last_cmd.get(name, 0) < 0.35:
                return "break"
            self._last_cmd[name] = now
            fn()
            return "break"
        return run

    # ---------------------------------------------------------------- layout
    def _build_menu(self):
        tk, a = self.tk, self.acc
        bar = tk.Menu(self.root)
        fm = tk.Menu(bar, tearoff=0)
        fm.add_command(label="Open Photo…", accelerator=f"{a}O", command=self._cmd("open", self.open_photo))
        fm.add_command(label="Match a Photo's Look…", accelerator=f"{a}M",
                       command=self._cmd("match", self.choose_reference))
        fm.add_separator()
        fm.add_command(label="Save Photo…", accelerator=f"{a}S", command=self._cmd("save", self.save_photo))
        fm.add_command(label="Export LUT (.cube)…", accelerator=f"{a}E",
                       command=self._cmd("lut", self.export_lut))
        fm.add_separator()
        fm.add_command(label="Save Recipe…", command=self.save_recipe)
        fm.add_command(label="Load Recipe / CS180 Look…", command=self.load_recipe)
        bar.add_cascade(label="File", menu=fm)
        em = tk.Menu(bar, tearoff=0)
        em.add_command(label="Undo", accelerator=f"{a}Z", command=self._cmd("undo", self.undo))
        em.add_command(label="Redo", accelerator=f"Shift+{a}Z", command=self._cmd("redo", self.redo))
        em.add_separator()
        em.add_command(label="Reset Sliders", command=self.reset_all)
        bar.add_cascade(label="Edit", menu=em)
        self.root.config(menu=bar)

    def _build_header(self):
        tk, ttk, T, a = self.tk, self.ttk, self.T, self.acc
        hdr = tk.Frame(self.root, bg=T["bg"])
        hdr.pack(fill="x", padx=16, pady=(12, 10))

        right = tk.Frame(hdr, bg=T["bg"])
        right.pack(side="right")
        tk.Label(hdr, text="◐", font=(self.f_title[0], 20), bg=T["bg"], fg=T["accent"]).pack(side="left")
        tk.Label(hdr, text=" Filter Studio", font=self.f_title, bg=T["bg"], fg=T["text"]).pack(side="left", padx=(0, 16))
        b = ttk.Button(hdr, text="Open Photo", command=self.open_photo)
        b.pack(side="left")
        self._hint(b, f"Open a photo to edit  ({a}O)")
        b = ttk.Button(hdr, text="Match a Look", command=self.choose_reference)
        b.pack(side="left", padx=(6, 0))
        self._hint(b, f"Copy the colors and mood of any photo you love  ({a}M)")
        self.name_label = tk.Label(hdr, text="", font=self.f_small, bg=T["bg"], fg=T["muted"], anchor="w")
        self.name_label.pack(side="left", padx=(14, 8), fill="x", expand=True)

        b = ttk.Button(right, text="Save Photo", style="Accent.TButton", command=self.save_photo)
        b.pack(side="right")
        self._hint(b, f"Save the edited photo at full size  ({a}S)")
        b = ttk.Button(right, text="Export LUT", command=self.export_lut)
        b.pack(side="right", padx=(0, 6))
        self._hint(b, f"Save the filter as a .cube LUT for Lightroom, Premiere, CapCut…  ({a}E)")

        more = ttk.Menubutton(right, text="Recipes")
        menu = tk.Menu(more, tearoff=0)
        menu.add_command(label="Save Recipe…", command=self.save_recipe)
        menu.add_command(label="Load Recipe / CS180 Look…", command=self.load_recipe)
        more["menu"] = menu
        more.pack(side="right", padx=(0, 6))
        self._hint(more, "Save your settings to reuse later, or load one of your CS180 project looks")

        cmp_btn = ttk.Button(right, text="Compare")
        cmp_btn.pack(side="right", padx=(0, 14))
        cmp_btn.bind("<ButtonPress-1>", lambda e: self._compare(True))
        cmp_btn.bind("<ButtonRelease-1>", lambda e: self._compare(False))
        self._hint(cmp_btn, "Hold to see the original photo  (or hold Space)")

        self.redo_btn = ttk.Button(right, text="↷", width=3, command=self.redo)
        self.redo_btn.pack(side="right", padx=(0, 6))
        self._hint(self.redo_btn, f"Redo  (Shift+{a}Z)")
        self.undo_btn = ttk.Button(right, text="↶", width=3, command=self.undo)
        self.undo_btn.pack(side="right", padx=(0, 4))
        self._hint(self.undo_btn, f"Undo  ({a}Z)")

    def _build_stage(self, parent):
        tk, ttk, T = self.tk, self.ttk, self.T
        left = tk.Frame(parent, bg=T["bg"])
        left.pack(side="left", fill="both", expand=True)

        # preset strip (packed first so it keeps its height at the bottom)
        strip = tk.Frame(left, bg=T["bg"])
        strip.pack(side="bottom", fill="x", pady=(12, 0))
        tk.Label(strip, text="PRESETS", font=self.f_section, bg=T["bg"], fg=T["muted"]).pack(anchor="w", pady=(0, 6))
        self.strip_canvas = tk.Canvas(strip, height=THUMB + 30, bg=T["bg"], highlightthickness=0,
                                      xscrollincrement=24)
        self.strip_canvas.pack(fill="x")
        inner = tk.Frame(self.strip_canvas, bg=T["bg"])
        self.strip_canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: self.strip_canvas.configure(scrollregion=self.strip_canvas.bbox("all")))
        for name in PRESETS:
            tile = tk.Frame(inner, bg=T["bg"], padx=2, pady=2, cursor="hand2")
            tile.pack(side="left", padx=(0, 8))
            img = tk.Label(tile, bg=T["card"], bd=0, cursor="hand2")
            img.pack()
            lbl = tk.Label(tile, text=name, font=self.f_small, bg=T["bg"], fg=T["muted"], cursor="hand2")
            lbl.pack(fill="x", pady=(4, 0))
            for w in (tile, img, lbl):
                w.bind("<Button-1>", lambda e, n=name: self.apply_preset(n))
            self.preset_tiles[name] = (tile, img, lbl)
        self._select_tile("Original")

        # photo stage
        self.stage = tk.Frame(left, bg=T["panel"])
        self.stage.pack(fill="both", expand=True)
        self.preview_label = tk.Label(self.stage, bg=T["panel"], bd=0)
        self.preview_label.place(relx=.5, rely=.5, anchor="center")
        self.badge = tk.Label(self.stage, text="ORIGINAL", bg="#000000", fg=T["text"],
                              font=self.f_section, padx=8, pady=3)
        self.stage.bind("<Configure>", self._on_stage_resize)

    def _build_sidebar(self, parent):
        tk, ttk, T = self.tk, self.ttk, self.T
        side = tk.Frame(parent, bg=T["panel"], width=SIDEBAR_W)
        side.pack(side="right", fill="y", padx=(12, 0))
        side.pack_propagate(False)
        canvas = tk.Canvas(side, bg=T["panel"], highlightthickness=0, yscrollincrement=18)
        sb = ttk.Scrollbar(side, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=T["panel"])
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width))
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        self.side_canvas = canvas

        # Matched look
        card = self._section(inner, "Matched look", MATCH_KEYS)
        self.match_empty = tk.Frame(card, bg=T["card"])
        tk.Label(self.match_empty, text="Copy the look of any photo you love.", font=self.f_bold,
                 bg=T["card"], fg=T["text"], anchor="w").pack(fill="x")
        tk.Label(self.match_empty, text="Pick a reference picture and its light and colors\n"
                                        "are matched onto your photo.",
                 font=self.f_small, bg=T["card"], fg=T["muted"], justify="left", anchor="w").pack(fill="x", pady=(2, 0))
        ttk.Button(self.match_empty, text="Choose a photo…", command=self.choose_reference).pack(anchor="w", pady=(10, 2))

        self.match_full = tk.Frame(card, bg=T["card"])
        self.ref_img = tk.Label(self.match_full, bg=T["card"], bd=0)
        self.ref_img.pack(anchor="w")
        row = tk.Frame(self.match_full, bg=T["card"])
        row.pack(fill="x", pady=(6, 4))
        self.ref_name = tk.Label(row, text="", font=self.f_small, bg=T["card"], fg=T["muted"], anchor="w")
        self.ref_name.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Remove", style="Small.TButton", command=self.remove_reference).pack(side="right")
        ttk.Button(row, text="Change", style="Small.TButton", command=self.choose_reference).pack(side="right", padx=4)
        for key, label, lo, hi, hint in MATCH_SLIDERS:
            self._add_slider(self.match_full, key, label, lo, hi, hint)
        self._show_match_card()

        for section, items in SLIDERS:
            card = self._section(inner, section, [k for k, *_ in items])
            for key, label, lo, hi, hint in items:
                self._add_slider(card, key, label, lo, hi, hint)

        tk.Frame(inner, bg=T["panel"], height=8).pack()
        ttk.Button(inner, text="Reset all sliders", command=self.reset_all).pack(fill="x", padx=14, pady=(6, 18))

    def _section(self, parent, title, keys):
        tk, T = self.tk, self.T
        head = tk.Frame(parent, bg=T["panel"])
        head.pack(fill="x", padx=14, pady=(14, 6))
        tk.Label(head, text=title.upper(), font=self.f_section, bg=T["panel"], fg=T["muted"]).pack(side="left")
        reset = tk.Label(head, text="Reset", font=self.f_small, bg=T["panel"], fg=T["faint"], cursor="hand2")
        reset.pack(side="right")
        reset.bind("<Button-1>", lambda e: self._reset_keys(keys))
        reset.bind("<Enter>", lambda e: reset.config(fg=T["accent"]))
        reset.bind("<Leave>", lambda e: reset.config(fg=T["faint"]))
        card = tk.Frame(parent, bg=T["card"], padx=12, pady=8)
        card.pack(fill="x", padx=14)
        return card

    def _add_slider(self, parent, key, label, lo, hi, hint):
        tk, ttk, T = self.tk, self.ttk, self.T
        row = tk.Frame(parent, bg=T["card"])
        row.pack(fill="x", pady=(5, 3))
        top = tk.Frame(row, bg=T["card"])
        top.pack(fill="x")
        name = tk.Label(top, text=label, font=self.f_body, bg=T["card"], fg=T["text"])
        name.pack(side="left")
        val = tk.Label(top, text="", font=self.f_small, bg=T["card"], fg=T["muted"])
        val.pack(side="right")
        self.value_labels[key] = val
        if key in HUE_KEYS:
            bar = HueBar(self, row, self.vars[key], T["card"])
            bar.pack(fill="x", pady=(5, 1))
            self.hue_bars[key] = bar
            widgets = (name, val, bar.c)
        else:
            sc = ttk.Scale(row, from_=lo, to=hi, orient="horizontal", variable=self.vars[key])
            sc.pack(fill="x", pady=(3, 0))
            widgets = (name, val, sc)
        for w in widgets:
            self._hint(w, f"{label}: {hint}")
        for w in (name, val):
            w.bind("<Double-Button-1>", lambda e, k=key: self._reset_keys([k]))
        self._update_value(key)

    def _show_match_card(self):
        if self.match_stats is None:
            self.match_full.pack_forget()
            self.match_empty.pack(fill="x")
        else:
            self.match_empty.pack_forget()
            self.match_full.pack(fill="x")

    def _bind_keys(self):
        r, m = self.root, self.mod
        for key, name, fn in (("o", "open", self.open_photo), ("m", "match", self.choose_reference),
                              ("s", "save", self.save_photo), ("e", "lut", self.export_lut),
                              ("z", "undo", self.undo)):
            r.bind_all(f"<{m}-{key}>", self._cmd(name, fn))
        for seq in (f"<{m}-Shift-z>", f"<{m}-Shift-Z>", "<Control-y>"):
            r.bind_all(seq, self._cmd("redo", self.redo))
        r.bind("<KeyPress-space>", lambda e: self._space(True))
        r.bind("<KeyRelease-space>", lambda e: self._space(False))
        for seq in ("<MouseWheel>", "<Shift-MouseWheel>", "<Button-4>", "<Button-5>"):
            r.bind_all(seq, self._on_wheel)

    def _on_wheel(self, e):
        w = self.root.winfo_containing(e.x_root, e.y_root)
        if w is None:
            return
        num = getattr(e, "num", None)
        if num == 4 or (num != 5 and e.delta > 0):
            step = -1
        elif num == 5 or e.delta < 0:
            step = 1
        else:
            return
        path = str(w)
        if path.startswith(str(self.side_canvas)):
            self.side_canvas.yview_scroll(step, "units")
        elif path.startswith(str(self.strip_canvas)):
            self.strip_canvas.xview_scroll(step, "units")

    # ----------------------------------------------------------------- state
    def params(self):
        return {k: float(round(v.get())) for k, v in self.vars.items()}

    def match(self):
        return (self.matcher, self.match_model) if self.match_model is not None else None

    def load_params(self, p):
        for k, v in DEFAULTS.items():
            self.vars[k].set(p.get(k, v))

    def _reset_keys(self, keys):
        for k in keys:
            self.vars[k].set(DEFAULTS[k])

    def reset_all(self):
        keep = {k: self.params()[k] for k in MATCH_KEYS} if self.match_stats is not None else {}
        self.load_params({**DEFAULTS, **keep})
        self._select_tile("Original")
        self._flash("Sliders reset.")

    def apply_preset(self, name):
        current = self.params()
        self.load_params({**PRESETS[name], **{k: current[k] for k in MATCH_KEYS}})
        self._select_tile(name)
        self._flash(f"Preset: {name}. Fine-tune it with the sliders on the right.")

    def _select_tile(self, name):
        self.active_preset = name
        T = self.T
        for n, (tile, _img, lbl) in self.preset_tiles.items():
            on = n == name
            tile.configure(bg=T["accent"] if on else T["bg"])
            lbl.configure(fg=T["text"] if on else T["muted"])

    def _on_change(self, key):
        self._update_value(key)
        if key in self.hue_bars:
            self.hue_bars[key].draw()
        if key in MATCH_KEYS:
            self._schedule_thumbs()
        self._schedule_render()
        self._schedule_history()

    def _update_value(self, key):
        lab = self.value_labels.get(key)
        if lab is None:
            return
        v = round(float(self.vars[key].get()))
        if key in HUE_KEYS:
            lab.configure(text="●", fg=_hex(hue_to_rgb(v)))
            return
        if key in PERCENT_KEYS:
            text = f"{v}%"
        elif RANGES[key][0] < 0:
            text = f"{v:+d}" if v else "0"
        else:
            text = str(v)
        changed = v != round(DEFAULTS[key])
        lab.configure(text=text, fg=self.T["accent"] if changed else self.T["muted"])

    # --------------------------------------------------------------- history
    def _snapshot(self):
        return (tuple(sorted(self.params().items())), self.match_stats, self.match_name, self.ref_thumb_pil)

    def _schedule_history(self):
        if self._restoring:
            return
        if self._hist_pending:
            self.root.after_cancel(self._hist_pending)
        self._hist_pending = self.root.after(350, self._commit_history)

    def _commit_history(self):
        self._hist_pending = None
        snap = self._snapshot()
        if self.hist_i >= 0:
            last = self.history[self.hist_i]
            if last[0] == snap[0] and last[1] is snap[1]:
                return
        del self.history[self.hist_i + 1:]
        self.history.append(snap)
        if len(self.history) > 100:
            self.history.pop(0)
        self.hist_i = len(self.history) - 1
        self._update_undo_buttons()

    def _update_undo_buttons(self):
        self.undo_btn.state(["!disabled"] if self.hist_i > 0 else ["disabled"])
        self.redo_btn.state(["!disabled"] if self.hist_i < len(self.history) - 1 else ["disabled"])

    def undo(self):
        if self._hist_pending:
            self.root.after_cancel(self._hist_pending)
            self._commit_history()
        if self.hist_i > 0:
            self.hist_i -= 1
            self._restore(self.history[self.hist_i])
            self._flash("Undo")

    def redo(self):
        if self.hist_i < len(self.history) - 1:
            self.hist_i += 1
            self._restore(self.history[self.hist_i])
            self._flash("Redo")

    def _restore(self, snap):
        params, stats, name, thumb = snap
        self._restoring = True
        try:
            self.load_params(dict(params))
            if stats is not self.match_stats:
                if stats is None:
                    self.remove_reference(quiet=True)
                else:
                    self._set_reference(stats, name, thumb, quiet=True)
        finally:
            self._restoring = False
        self._update_undo_buttons()

    # ----------------------------------------------------------- matched look
    def choose_reference(self):
        path = self._ask("open", title="Pick a photo whose look you want to copy",
                         filetypes=[("Images", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp "
                                               "*.dng *.arw *.cr2 *.cr3 *.nef *.raf *.rw2 *.orf"),
                                    ("All files", "*.*")])
        if not path:
            return
        self.root.config(cursor="watch")
        self.root.update()
        try:
            ref = self.matcher.load_reference(path)
            stats = self.matcher.reference_stats(ref)
        except Exception as exc:
            self._info("Couldn't use that photo", str(exc), True)
            return
        finally:
            self.root.config(cursor="")
        thumb = Image.fromarray((np.clip(ref, 0, 1) * 255).astype(np.uint8))
        thumb.thumbnail((SIDEBAR_W - 60, 180), Image.LANCZOS)
        self._set_reference(stats, os.path.splitext(os.path.basename(path))[0], thumb)

    def _set_reference(self, stats, name, thumb=None, quiet=False):
        self.match_stats, self.match_name, self.ref_thumb_pil = stats, name, thumb
        if thumb is not None:
            self._ref_tk = self.ImageTk.PhotoImage(thumb)
            self.ref_img.configure(image=self._ref_tk, text="")
        else:
            self._ref_tk = None
            self.ref_img.configure(image="", text="(no preview image)", fg=self.T["faint"],
                                   font=self.f_small)
        self.ref_name.configure(text=name)
        self._show_match_card()
        self._refit()
        self._refresh_thumbs()
        self._schedule_render()
        self._schedule_history()
        if not quiet:
            self._flash(f"Copying the look of “{name}”. Adjust Look amount, Copy light and Copy colors to taste.")

    def remove_reference(self, quiet=False):
        self.match_stats = self.match_model = self.match_name = self.ref_thumb_pil = None
        self._ref_tk = None
        self._show_match_card()
        self._refresh_thumbs()
        self._schedule_render()
        self._schedule_history()
        if not quiet:
            self._flash("Matched look removed.")

    def _refit(self):
        if self.match_stats is None or self.fit_src is None:
            self.match_model = None
            return
        try:
            self.match_model = self.matcher.fit(self.fit_src, self.match_stats)
        except Exception as exc:
            self.match_model = None
            self._info("Couldn't match the look", str(exc), True)

    # --------------------------------------------------------------- preview
    def _load_source(self, img, name):
        self.source = img
        mid = img.copy()
        mid.thumbnail((PREVIEW_CAP, PREVIEW_CAP), Image.LANCZOS)
        self.source_mid = mid
        fit = mid.copy()
        fit.thumbnail((1280, 1280), Image.LANCZOS)
        self.fit_src = np.asarray(fit, dtype=np.float32) / 255.0
        s = min(mid.size)
        left, top = (mid.width - s) // 2, (mid.height - s) // 2
        self.thumb_src = np.asarray(mid.crop((left, top, left + s, top + s)).resize((THUMB, THUMB), Image.LANCZOS))
        self.photo_name = name
        self.name_label.configure(text=f"{name}  ·  {img.width}×{img.height}")
        self.preview_src = None
        self._refit()
        self._fit_preview()
        self._refresh_thumbs()

    def _on_stage_resize(self, _e):
        if self._resize_pending:
            self.root.after_cancel(self._resize_pending)
        self._resize_pending = self.root.after(120, self._fit_preview)

    def _fit_preview(self):
        self._resize_pending = None
        if self.source_mid is None:
            return
        w = max(200, int(self.stage.winfo_width()) - 40)
        h = max(200, int(self.stage.winfo_height()) - 40)
        img = self.source_mid.copy()
        img.thumbnail((w, h), Image.LANCZOS)
        if self.preview_src is not None and self.preview_src.shape[:2] == (img.height, img.width):
            return
        self.preview_src = np.asarray(img)
        self._render_now()

    def _schedule_render(self):
        if self._pending:
            self.root.after_cancel(self._pending)
        self._pending = self.root.after(15, self._render_now)

    def _render_now(self):
        self._pending = None
        if self.preview_src is None:
            return
        self.preview_out = render(self.preview_src, self.params(), self.match())
        self._show()

    def _show(self):
        arr = self.preview_src if self._comparing else self.preview_out
        if arr is None:
            return
        self._tk_img = self.ImageTk.PhotoImage(Image.fromarray(arr))
        self.preview_label.configure(image=self._tk_img)
        if self._comparing:
            self.badge.place(x=14, y=14)
        else:
            self.badge.place_forget()

    def _schedule_thumbs(self):
        if self._thumbs_pending:
            self.root.after_cancel(self._thumbs_pending)
        self._thumbs_pending = self.root.after(250, self._refresh_thumbs)

    def _refresh_thumbs(self):
        self._thumbs_pending = None
        if self.thumb_src is None:
            return
        current = self.params()
        for name, (_tile, img_label, _lbl) in self.preset_tiles.items():
            p = {**PRESETS[name], **{k: current[k] for k in MATCH_KEYS}}
            arr = render(self.thumb_src, p, self.match())
            self._thumb_imgs[name] = self.ImageTk.PhotoImage(Image.fromarray(arr))
            img_label.configure(image=self._thumb_imgs[name], width=THUMB, height=THUMB)

    def _compare(self, on):
        if self._comparing == on:
            return
        self._comparing = on
        self._show()

    def _space(self, down):
        # Key auto-repeat sends release+press pairs; ignore a release followed quickly by a press.
        if self._space_after:
            self.root.after_cancel(self._space_after)
            self._space_after = None
        if down:
            self._compare(True)
        else:
            self._space_after = self.root.after(60, lambda: self._compare(False))

    # ------------------------------------------------------------ file stuff
    def _ask(self, kind, **kw):
        from tkinter import filedialog
        func = filedialog.askopenfilename if kind == "open" else filedialog.asksaveasfilename
        kw = {k: v for k, v in kw.items() if v is not None}
        return func(parent=self.root, **kw)

    def _info(self, title, msg, error=False):
        from tkinter import messagebox
        (messagebox.showerror if error else messagebox.showinfo)(title, msg, parent=self.root)

    def open_photo(self):
        path = self._ask("open", title="Choose a photo",
                         filetypes=[("Images", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp *.heic"),
                                    ("All files", "*.*")])
        if not path:
            return
        try:
            img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as exc:
            self._info("Couldn't open photo", f"{exc}\n\n(HEIC photos may need converting to JPG first.)", True)
            return
        self._load_source(img, os.path.splitext(os.path.basename(path))[0])
        self._flash(f"Opened {os.path.basename(path)}")

    def save_photo(self):
        path = self._ask("save", title="Save edited photo", defaultextension=".jpg",
                         initialfile=f"{self.photo_name.replace(' ', '_')}_filtered.jpg",
                         filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")])
        if not path:
            return
        self.status.config(text="Saving… (big photos can take a few seconds)", fg=self.T["muted"])
        self.root.config(cursor="watch")
        self.root.update()
        try:
            out = Image.fromarray(render(np.asarray(self.source), self.params(), self.match()))
            if path.lower().endswith((".jpg", ".jpeg")):
                out.save(path, quality=95)
            else:
                out.save(path)
            self._flash(f"Saved {os.path.basename(path)}")
        except Exception as exc:
            self._info("Couldn't save", str(exc), True)
        finally:
            self.root.config(cursor="")

    def export_lut(self):
        base = self.match_name or self.active_preset
        name = base.replace(" ", "_").replace("&", "and")
        path = self._ask("save", title="Export LUT", defaultextension=".cube",
                         initialfile=f"My_{name}_filter.cube",
                         filetypes=[("Cube LUT", "*.cube")])
        if not path:
            return
        p = self.params()
        export_cube(path, p, self.match())
        notes = []
        if p["grain"] or p["vignette"]:
            notes.append("Grain and vignette can't be stored in a LUT, so add those in your editing app.")
        if self.match_model is not None:
            notes.append(f"The matched look was fitted to “{self.photo_name}”. It's a fixed LUT, "
                         "so it works best on photos with similar lighting.")
        if notes:
            self._info("LUT exported",
                       f"Saved {os.path.basename(path)}. Load it in Lightroom, Photoshop, Premiere, "
                       "DaVinci Resolve, Final Cut, CapCut, VN or FFmpeg."
                       + "".join("\n\n" + n for n in notes))
        self._flash(f"Exported {os.path.basename(path)}. Load it in Lightroom, Premiere, CapCut, Resolve…")

    def save_recipe(self):
        path = self._ask("save", title="Save recipe", defaultextension=".json",
                         initialfile="my_filter_recipe.json",
                         filetypes=[("Filter recipe", "*.json")])
        if not path:
            return
        recipe = {"format": "filter-studio-1", "settings": self.params()}
        if self.match_stats is not None:
            recipe["match"] = {"name": self.match_name, "stats": self.match_stats}
        with open(path, "w") as fh:
            json.dump(recipe, fh, indent=2)
        self._flash(f"Saved recipe {os.path.basename(path)}")

    def load_recipe(self):
        d = project_filters_dir()
        looks = os.path.join(d, "looks") if d else None
        path = self._ask("open", title="Load a recipe, or a CS180 look (looks/*.json)",
                         initialdir=looks if looks and os.path.isdir(looks) else None,
                         filetypes=[("Recipe or look", "*.json")])
        if not path:
            return
        try:
            with open(path) as fh:
                data = json.load(fh)
            name = os.path.splitext(os.path.basename(path))[0]
            if data.get("format") == "photofilter-1":           # CS180 project look
                settings, stats, name = recipe_from_project_look(data)
                self.load_params(settings)
                self._set_reference(stats, name, self._look_thumb(data, path), quiet=True)
                self._select_tile("Original")
                self._flash(f"Loaded CS180 look “{name}” (main controls only; HSL, zones, regions, "
                            "clarity and texture aren't carried over).", 7000)
                return
            settings = data.get("settings", data)                # new or older recipe files
            self.load_params(settings)
            if "match" in data:
                self._set_reference(data["match"]["stats"], data["match"].get("name") or name, quiet=True)
            elif self.match_stats is not None:
                self.remove_reference(quiet=True)
            self._flash(f"Loaded recipe {os.path.basename(path)}")
        except Exception as exc:
            self._info("Couldn't load recipe", str(exc), True)

    @staticmethod
    def _look_thumb(look, look_path):
        """Thumbnail of a CS180 look's source photo, if it's still on disk."""
        src = look.get("source")
        if not src:
            return None
        look_dir = os.path.dirname(os.path.abspath(look_path))
        candidates = [src] if os.path.isabs(src) else [
            os.path.join(os.path.dirname(look_dir), src),   # relative to filters/
            os.path.join(look_dir, src)]
        for c in candidates:
            try:
                img = ImageOps.exif_transpose(Image.open(c)).convert("RGB")
                img.thumbnail((SIDEBAR_W - 60, 180), Image.LANCZOS)
                return img
            except Exception:
                continue
        return None


def main():
    try:
        import tkinter as tk
        from PIL import ImageTk  # noqa: F401
    except ImportError as exc:
        print("The window toolkit (Tkinter) isn't available:", exc)
        print("On a Mac, install Python from python.org, or run: brew install python-tk")
        sys.exit(1)
    root = tk.Tk()
    FilterStudio(root)
    root.mainloop()


if __name__ == "__main__":
    main()
