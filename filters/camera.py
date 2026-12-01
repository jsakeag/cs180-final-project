#!/usr/bin/env python3
"""Webcam app: face lenses (editable face mesh) + photo-matched colour filters.

    python camera.py                          # lenses in lenses/, colour filters in looks/
    python camera.py --lens alien --look golden
    python camera.py --camera 1 --strength 0.6

Face lenses: the 478-point MediaPipe face mesh is tracked on every frame. A
lens moves mesh vertices (in face coordinates, so it follows your head) and
the image is warped to match. Drag mesh vertices with the mouse to edit a lens;
nearby vertices follow with a soft falloff (the brush). Press e to freeze the
frame while you edit, w to save.

Colour filters: made from a reference photo with make_filter.py. They're
refitted to what the camera sees every --refit seconds and applied after the
lens. Snapshots re-render the colour with the full pipeline.

Effects: layer stacks from stacks/ (glow, grain, vignette, gradients...,
each with a blend mode and opacity; see layers.py), applied last. A layer
can be masked to a face region (lips, eyes, skin, background...) and follows
the face.

Keys work in the video window or the terminal; h shows / hides them on screen.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import facemesh as fm
import layers as L
import livegrade as lg
import photofilter as pf
import ui
from make_filter import add_control_args, controls_from_args

PICK_PX = 18            # how close a click must be to a vertex
VIEWS = ['after', 'split', 'before']
CONTROLS = [
    ('n / p', 'next / previous lens'),
    ('drag', 'move mesh vertices'),
    ('[ / ]', 'brush smaller / bigger'),
    ('e', 'freeze frame to edit / back'),
    ('u / r', 'undo / clear lens edits'),
    ('w', 'save lens'),
    ('g', 'mesh overlay on / off'),
    ('c / x', 'next / previous colour filter'),
    ('- / =', 'colour strength down / up'),
    ('l', 'lock colour fit / unlock'),
    ('f / d', 'next / previous effect stack'),
    ('v', 'view: after / split / before'),
    ('space', 'snapshot'),
    ('m', 'mirror'),
    ('h', 'show / hide controls'),
    ('q', 'quit'),
]


def _pick(items, name, kind):
    names = [i['name'] for i in items]
    if name not in names:
        raise SystemExit(f'no {kind} named {name!r}; have: {", ".join(names)}')
    return names.index(name)


class App:
    def __init__(self, args):
        self.args = args
        # lenses
        fm.write_presets()
        order = list(fm.PRESETS)
        paths = sorted(fm.LENS_DIR.glob('*.json'),
                       key=lambda p: (order.index(p.stem) if p.stem in order else len(order), p.stem))
        self.lenses = [fm.load_lens(p) for p in paths]
        self.li = _pick(self.lenses, args.lens, 'lens') if args.lens else 0
        # colour filters
        paths = args.looks or sorted((fm.HERE / 'looks').glob('*.json'))
        self.looks = [pf.load_filter(p) for p in paths]
        overrides, hsl, _ = controls_from_args(args)
        self.grader = lg.Grader(self.looks, (overrides, hsl), args.refit, float(np.clip(args.smooth, 0, .99))) \
            if self.looks else None
        self.ci = -1                                          # -1: no colour filter
        if args.look:
            self.ci = _pick(self.looks, args.look, 'colour filter')
        elif args.looks:
            self.ci = 0                                       # filters named on the command line: start on the first
        if self.ci >= 0:
            self.grader.index = self.ci
        # effect stacks
        self.stacks = [L.Stack(s) for s in L.list_stacks()]
        self.si = _pick([s.stack for s in self.stacks], args.fx, 'effect stack') if args.fx else -1
        # state
        self.tracker = fm.FaceTracker()
        self.mirror = not args.no_mirror
        self.mesh, self.frozen, self.view = True, False, 0
        self.controls = ui.Controls(CONTROLS)
        self.brush = .15                    # falloff radius, face units (eye distance = 1)
        self.frame = self.pts = self.dst = None
        self.drag = None                    # (vertex, last mouse position)
        self.hover = None
        self.undo = []
        self.message, self.message_until = '', 0.

    @property
    def lens(self):
        return self.lenses[self.li]

    @property
    def colour_on(self):
        return self.ci >= 0 and self.grader is not None

    @property
    def stack(self):
        return self.stacks[self.si] if self.si >= 0 else None

    def say(self, text, secs=2.5):
        self.message, self.message_until = text, time.time() + secs
        print(text)

    # --- lens editing -------------------------------------------------------
    def nearest(self, x, y):
        if self.pts is None:
            return None
        dst = fm.apply_lens(self.pts, self.lens)
        d = np.hypot(dst[:, 0] - x, dst[:, 1] - y)
        i = int(np.argmin(d))
        return i if d[i] <= PICK_PX else None

    def on_mouse(self, event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.controls.click(x, y):
                return
            i = self.nearest(x, y)
            if i is not None:
                self.undo.append(self.lens['offsets'].copy())
                self.undo = self.undo[-50:]
                self.drag = (i, np.array([x, y], dtype='float32'))
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drag is not None and self.pts is not None:
                i, last = self.drag
                now = np.array([x, y], dtype='float32')
                frame = fm.face_frame(self.pts)
                d_face = np.linalg.solve(frame[1], now - last)          # pixels -> face units
                f = fm.to_face(self.pts, frame)
                w = np.exp(-((f - f[i]) ** 2).sum(1) / (2 * self.brush ** 2))
                self.lens['offsets'] += (w[:, None] * d_face).astype('float32')
                self.drag = (i, now)
            else:
                self.hover = self.nearest(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drag = None

    def save_lens(self):
        lens = self.lens
        name = lens['name']
        if name in fm.PRESETS:              # keep presets; save edits as a new lens
            base = 'custom' if name == 'none' else name
            k = 1
            while (fm.LENS_DIR / f'{base}_{k}.json').exists():
                k += 1
            new = fm.new_lens(f'{base}_{k}', lens['ops'])
            new['offsets'][:] = lens['offsets']
            lens['offsets'][:] = 0                     # preset goes back to how it was
            self.lenses.insert(self.li + 1, new)
            self.li += 1
            lens = new
        fm.save_lens(lens, fm.LENS_DIR / f"{lens['name']}.json")
        self.say(f"saved {lens['path']}")

    # --- colour -------------------------------------------------------------
    def set_colour(self, step):
        if not self.looks:
            self.say('no colour filters in looks/ (make one with make_filter.py)')
            return
        self.ci = (self.ci + 1 + step) % (len(self.looks) + 1) - 1
        if self.ci >= 0:
            self.grader.index = self.ci
            self.grader.strength = None
            self.grader.changed(refit=True)

    # --- frame --------------------------------------------------------------
    def render(self, frame, pts):
        """-> (warped frame, colour-graded output, moved landmarks or None)"""
        warped, dst = frame, None
        if pts is not None:
            dst = fm.apply_lens(pts, self.lens)
            warped = fm.warp(frame, pts, dst)
        out = warped
        if self.colour_on and self.grader.table is not None:
            out = lg.apply_table(warped, self.grader.table)
        if self.stack is not None:
            out = self.stack.bgr(out, dst)              # face masks follow the lens-moved landmarks
        self.dst = dst
        return warped, out, dst

    def compose(self, frame, out, dst, fps):
        view = VIEWS[self.view]
        if view == 'before':
            shown = frame.copy()
        elif view == 'split':
            shown = out.copy()
            half = frame.shape[1] // 2
            shown[:, :half] = frame[:, :half]
        else:
            shown = out.copy()
        if dst is not None and self.mesh and view != 'before':
            shown = fm.draw_mesh(shown, dst)
            if self.frozen or self.drag is not None or self.hover is not None:
                for p in np.round(dst).astype(int):
                    cv2.circle(shown, tuple(p), 1, (255, 255, 255), -1, cv2.LINE_AA)
            i = self.drag[0] if self.drag else self.hover
            if i is not None:
                c = tuple(np.round(dst[i]).astype(int))
                r = int(self.brush * fm.face_scale(self.pts))
                cv2.circle(shown, c, 5, (0, 200, 255), -1, cv2.LINE_AA)
                cv2.circle(shown, c, max(r, 6), (0, 200, 255), 1, cv2.LINE_AA)
        if view == 'split':
            x = shown.shape[1] // 2
            cv2.line(shown, (x, 0), (x, shown.shape[0]), (255, 255, 255), 1)

        edited = '*' if np.abs(self.lens['offsets']).max() > 0 else ''
        if self.colour_on:
            c, _ = self.grader.controls()
            colour = f"{self.grader.filter['name']} {c['strength']:.2f}{' locked' if self.grader.locked else ''}"
        else:
            colour = 'none'
        fx = self.stack.name if self.stack is not None else 'none'
        status = (f"lens {self.lens['name']}{edited}   colour {colour}   fx {fx}   {view}"
                  f"{'   FROZEN' if self.frozen else ''}   {fps:.0f} fps")
        ui.label(shown, status, 24)
        y = 50
        if self.pts is None:
            ui.label(shown, 'no face found', y); y += 24
        if self.colour_on and self.grader.table is None:
            ui.label(shown, 'fitting colour...', y); y += 24
        if time.time() < self.message_until:
            ui.label(shown, self.message, y); y += 24
        self.controls.draw(shown)
        return shown

    def snapshot(self, frame, warped):
        outdir = Path(self.args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        look = self.grader.filter['name'] if self.colour_on else 'none'
        fx = f'_{self.stack.name}' if self.stack is not None else ''
        stem = outdir / f"cam_{self.lens['name']}_{look}{fx}_{time.strftime('%Y%m%d-%H%M%S')}"
        rgb = lg.grade_full(warped, self.grader) if self.colour_on else lg.to_rgb(warped)   # full colour pipeline
        if self.stack is not None:
            rgb = self.stack(rgb, self.dst)
        pf.save_image(rgb, f'{stem}.jpg')
        cv2.imwrite(f'{stem}_before.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.say(f'saved {stem}.jpg')

    # --- main loop ------------------------------------------------------------
    def handle(self, key, frame, warped):
        """Returns False to quit."""
        k = chr(key) if 0 <= key < 256 else ''
        if k in ('q', '\x1b'):
            return False
        elif k in ('n', 'p'):
            self.li = (self.li + (1 if k == 'n' else -1)) % len(self.lenses)
            self.undo.clear()
        elif k in ('c', 'x'):
            self.set_colour(1 if k == 'c' else -1)
        elif k in ('-', '=', '+'):
            if not self.colour_on:
                self.say('no colour filter on (c to pick one)')
            else:
                c, _ = self.grader.controls()
                self.grader.strength = float(np.clip(c['strength'] + (-.05 if k == '-' else .05), 0, 1))
                self.grader.changed()
        elif k == 'l':
            if not self.colour_on:
                self.say('no colour filter on (c to pick one)')
            else:
                self.grader.locked = not self.grader.locked
                self.say('colour fit locked' if self.grader.locked else 'colour adapting live')
        elif k in ('f', 'd'):
            if not self.stacks:
                self.say('no effect stacks in stacks/')
            else:
                self.si = (self.si + 1 + (1 if k == 'f' else -1)) % (len(self.stacks) + 1) - 1
                self.say(f'effects: {self.stack.name if self.stack is not None else "none"}')
        elif k in ('[', ']'):
            self.brush = float(np.clip(self.brush * (1.25 if k == ']' else .8), .03, 1.5))
        elif k == 'e':
            self.frozen = not self.frozen and self.pts is not None
            self.say('frozen: drag vertices, e to go live' if self.frozen else 'live')
        elif k == 'u':
            if self.undo:
                self.lens['offsets'][:] = self.undo.pop()
        elif k == 'r':
            self.undo.append(self.lens['offsets'].copy())
            self.lens['offsets'][:] = 0
            self.say('lens edits cleared (u to undo)')
        elif k == 'w':
            self.save_lens()
        elif k == 'g':
            self.mesh = not self.mesh
            self.say(f"mesh overlay {'on' if self.mesh else 'off'}")
        elif k == 'v':
            self.view = (self.view + 1) % len(VIEWS)
            self.say(VIEWS[self.view])
        elif k == 'm':
            self.mirror = not self.mirror
            self.say(f"mirror {'on' if self.mirror else 'off'}")
        elif k == 'h':
            self.controls.toggle()
        elif k == ' ':
            self.snapshot(frame, warped)
        return True

    def run(self):
        cap = cv2.VideoCapture(self.args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f'Could not read from camera {self.args.camera}. On macOS, allow camera access for '
                             'the app you run this from (System Settings > Privacy & Security > Camera).')
        if self.grader is not None:
            self.grader.push(frame)
            self.grader.start()
        win = 'camera'
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)
        keys = ui.Keys()
        print('keys work in the video window or in this terminal (h: controls, q: quit)')
        fps, t_prev = 0., time.time()
        try:
            while True:
                if not self.frozen:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if self.mirror:
                        frame = np.ascontiguousarray(frame[:, ::-1])
                    self.frame = frame
                    self.pts = self.tracker(frame)
                    if self.grader is not None:
                        self.grader.push(frame)
                else:
                    time.sleep(.01)
                warped, out, dst = self.render(self.frame, self.pts)
                now = time.time()
                fps = .9 * fps + .1 / max(now - t_prev, 1e-6)
                t_prev = now
                cv2.imshow(win, self.compose(self.frame, out, dst, fps))
                if not self.handle(keys.wait(1), self.frame, warped):
                    break
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            keys.close()
            cap.release()
            self.tracker.close()
            cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('looks', nargs='*', help='colour filter .json files (default: all in looks/)')
    ap.add_argument('--lens', help='lens to start with (name in lenses/)')
    ap.add_argument('--look', help='colour filter to start with (name)')
    ap.add_argument('--fx', help='effect stack to start with (name in stacks/)')
    ap.add_argument('--camera', type=int, default=0, help='camera index (default 0)')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--refit', type=float, default=2.0, help='seconds between colour refits (default 2)')
    ap.add_argument('--smooth', type=float, default=.6,
                    help='0-1, how much each colour refit keeps of the previous one (default .6)')
    ap.add_argument('--no-mirror', action='store_true', help="don't mirror the preview")
    ap.add_argument('-o', '--outdir', default=str(fm.HERE / 'out'))
    add_control_args(ap)
    App(ap.parse_args()).run()


if __name__ == '__main__':
    main()
