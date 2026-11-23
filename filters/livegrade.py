"""Real-time colour filters: fit a filter to webcam frames and keep a lookup table ready.

Like a photo filter, the curves are refitted to what the camera sees: every
`refit` seconds a background thread fits the filter to the latest frame and
bakes the global grade into a lookup table, smoothed over time so it doesn't
flicker. Each displayed frame is then a single table lookup (~15 ms at 720p).
The table has no regions, clarity or texture (like a .cube LUT); grade_full()
renders a frame with the full pipeline, for snapshots.
"""
import threading
import time

import numpy as np

import photofilter as pf

BITS = 7                        # table resolution per channel (128^3 entries, 6 MB)
SHIFT = 8 - BITS
N = 1 << BITS
LUT_SIZE = 33                   # baked grade, then expanded to the table
FIT_EDGE = 640                  # webcam frames are fitted at this size (fast enough to refit live)


def expand_table(lut):
    """33^3 [b,g,r]-indexed float LUT -> flat uint8 BGR table indexed by
    (R>>SHIFT, G>>SHIFT, B>>SHIFT)."""
    g = ((np.arange(N) << SHIFT) + (1 << SHIFT) / 2 - .5) / 255
    rr, gg, bb = np.meshgrid(g, g, g, indexing='ij')
    rgb = np.stack([rr, gg, bb], -1).astype('float32')
    out = pf.apply_lut(rgb, lut)
    return np.clip(out[..., ::-1] * 255 + .5, 0, 255).astype(np.uint8).reshape(-1, 3)


def apply_table(bgr, table):
    b, g, r = (bgr[..., i] >> SHIFT for i in range(3))
    idx = (r.astype(np.int32) << (2 * BITS)) | (g.astype(np.int32) << BITS) | b
    return table[idx]


def to_rgb(bgr):
    return bgr[..., ::-1].astype('float32') / 255


class Grader(threading.Thread):
    """Fits the current filter to recent frames and keeps a lookup table ready."""

    def __init__(self, filters, overrides, refit, smooth):
        super().__init__(daemon=True)
        self.filters, self.overrides = filters, overrides
        self.refit, self.smooth = refit, smooth
        self.index = 0
        self.strength = None            # live override, set from the keyboard
        self.locked = False
        self.frame = None
        self.table = None
        self.models = None              # last fit, for snapshots
        self.lut = None
        self.busy = False
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.reset = True               # next bake replaces instead of blending

    @property
    def filter(self):
        return self.filters[self.index]

    def controls(self):
        f = self.filter
        c = {**f['controls'], **self.overrides[0]}
        if self.strength is not None:
            c['strength'] = self.strength
        return c, {**f['hsl'], **self.overrides[1]}

    def push(self, bgr):
        with self.lock:
            self.frame = bgr

    def changed(self, refit=False):
        """Filter or controls changed: rebake now (refitting if asked)."""
        if refit:
            self.models = None
        self.reset = True
        self.wake.set()

    def run(self):
        last_fit = 0.
        while True:
            self.wake.wait(timeout=.05)
            self.wake.clear()
            with self.lock:
                frame = self.frame
            if frame is None:
                continue
            due = not self.locked and time.time() - last_fit >= self.refit
            if not (due or self.reset or self.models is None):
                continue
            self.busy = True
            reset = self.reset
            self.reset = False
            if due or self.models is None:
                small = pf.downsize(to_rgb(frame), FIT_EDGE)
                self.models = pf.fit(small, self.filter)
                last_fit = time.time()
            controls, hsl = self.controls()
            lut = pf.bake_lut(self.models['global'], controls, hsl, size=LUT_SIZE)
            if self.lut is not None and not reset:
                lut = self.smooth * self.lut + (1 - self.smooth) * lut
            self.lut = lut
            self.table = expand_table(lut)
            self.busy = False


def grade_full(bgr, grader):
    """Full-pipeline grade of one BGR frame with the grader's filter and controls -> float RGB."""
    controls, hsl = grader.controls()
    rgb = to_rgb(bgr)
    return pf.render(rgb, pf.fit(rgb, grader.filter), controls, hsl)
