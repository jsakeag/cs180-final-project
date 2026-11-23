#!/usr/bin/env python3
"""Live webcam mode: see a filter (or several) on your camera in real time.

    python live.py looks/amber.json
    python live.py looks/*.json --camera 1 --width 1920 --height 1080

Like a photo filter, the curves are refitted to what the camera sees: every
--refit seconds a background thread fits the filter to the latest frame and
bakes the global grade into a lookup table, smoothed over time so it doesn't
flicker. Each displayed frame is then a single table lookup, so it runs at
camera speed. The live view has no regions, clarity or texture (like a .cube
LUT); snapshots are rendered with the full pipeline.

Keys (in the video window or the terminal):
    space   snapshot -> out/live_<filter>_<time>.jpg (and _before.jpg)
    n / p   next / previous filter
    - / =   strength down / up
    v       view: after / split / before
    l       lock the current fit (stop refitting) / unlock
    m       mirror on / off
    q, esc  quit

macOS: the first run asks for camera access for your terminal (or VS Code).
If the window stays black, allow it in System Settings > Privacy & Security >
Camera and run again.
"""
import argparse
import threading
import time
from pathlib import Path

import numpy as np

import photofilter as pf
import ui
from make_filter import add_control_args, controls_from_args

try:
    import cv2
except ImportError:
    raise SystemExit('live.py needs OpenCV: pip install opencv-python')

BITS = 7                        # table resolution per channel (128^3 entries, 6 MB)
SHIFT = 8 - BITS
N = 1 << BITS
LUT_SIZE = 33                   # baked grade, then expanded to the table
FIT_EDGE = 640                  # webcam frames are fitted at this size (fast enough to refit live)
VIEWS = ['after', 'split', 'before']
CONTROLS = [('space', 'snapshot'), ('n / p', 'next / previous filter'), ('- / =', 'strength down / up'),
            ('v', 'view: after / split / before'), ('l', 'lock the fit / unlock'), ('m', 'mirror'),
            ('h', 'show / hide controls'), ('q', 'quit')]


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


def snapshot(bgr, grader, outdir):
    controls, hsl = grader.controls()
    rgb = to_rgb(bgr)
    models = pf.fit(rgb, grader.filter)        # full pipeline, fitted to this exact frame
    out = pf.render(rgb, models, controls, hsl)
    stem = Path(outdir) / f"live_{grader.filter['name']}_{time.strftime('%Y%m%d-%H%M%S')}"
    pf.save_image(out, f'{stem}.jpg')
    pf.save_image(rgb, f'{stem}_before.jpg')
    return f'{stem}.jpg'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('filters', nargs='+', help='filter .json files made by make_filter.py (n/p to switch)')
    ap.add_argument('--camera', type=int, default=0, help='camera index (default 0)')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--refit', type=float, default=2.0, help='seconds between refits (default 2)')
    ap.add_argument('--smooth', type=float, default=.6,
                    help='0-1, how much each refit keeps of the previous grade (default .6)')
    ap.add_argument('--no-mirror', action='store_true', help="don't mirror the preview")
    ap.add_argument('-o', '--outdir', default=str(Path(__file__).parent / 'out'))
    add_control_args(ap)
    args = ap.parse_args()

    filters = [pf.load_filter(p) for p in args.filters]
    overrides, hsl, _ = controls_from_args(args)
    grader = Grader(filters, (overrides, hsl), args.refit, float(np.clip(args.smooth, 0, .99)))

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f'Could not read from camera {args.camera}. On macOS, allow camera access for your '
                         'terminal in System Settings > Privacy & Security > Camera, then run again.')
    grader.push(frame)
    grader.start()

    win = 'photofilter live'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    controls = ui.Controls(CONTROLS)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: ev == cv2.EVENT_LBUTTONDOWN and controls.click(x, y))
    mirror, view = not args.no_mirror, 0
    message, message_until = '', 0.
    keys = ui.Keys()
    print('keys work in the video window or in this terminal (q: quit)')
    fps, t_prev = 0., time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        grader.push(frame)
        table = grader.table
        graded = frame if table is None else apply_table(frame, table)
        if VIEWS[view] == 'after':
            shown = graded
        elif VIEWS[view] == 'before':
            shown = frame
        else:  # split: left before, right after (in the mirrored view too)
            shown = graded.copy()
            half = frame.shape[1] // 2
            if mirror:
                shown[:, half:] = frame[:, half:]
            else:
                shown[:, :half] = frame[:, :half]
        if mirror:
            shown = shown[:, ::-1]
        shown = np.ascontiguousarray(shown)
        if VIEWS[view] == 'split':
            cv2.line(shown, (shown.shape[1] // 2, 0), (shown.shape[1] // 2, shown.shape[0]), (255, 255, 255), 1)

        now = time.time()
        fps = .9 * fps + .1 / max(now - t_prev, 1e-6)
        t_prev = now
        c, _ = grader.controls()
        status = (f"{grader.filter['name']} ({grader.index + 1}/{len(filters)})  strength {c['strength']:.2f}"
                  f"  {VIEWS[view]}{'  LOCKED' if grader.locked else ''}  {fps:.0f} fps")
        ui.label(shown, status, 26)
        if table is None:
            ui.label(shown, 'fitting...', 52)
        elif now < message_until:
            ui.label(shown, message, 52)
        controls.draw(shown)
        cv2.imshow(win, shown)

        key = keys.wait(1)
        if key in (ord('q'), 27):
            break
        elif key == ord(' '):
            path = snapshot(frame[:, ::-1] if mirror else frame, grader, args.outdir)
            message, message_until = f'saved {path}', now + 3
            print(f'snapshot -> {path}')
        elif key in (ord('n'), ord('p')):
            grader.index = (grader.index + (1 if key == ord('n') else -1)) % len(filters)
            grader.strength = None
            grader.changed(refit=True)
        elif key in (ord('-'), ord('='), ord('+')):
            step = -.05 if key == ord('-') else .05
            grader.strength = float(np.clip(c['strength'] + step, 0, 1))
            grader.changed()
        elif key == ord('v'):
            view = (view + 1) % len(VIEWS)
        elif key == ord('l'):
            grader.locked = not grader.locked
            message, message_until = ('fit locked' if grader.locked else 'refitting live'), now + 2
        elif key == ord('m'):
            mirror = not mirror
        elif key == ord('h'):
            controls.toggle()
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    keys.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
