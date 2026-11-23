#!/usr/bin/env python3
"""Face lenses on your webcam: a tracked face mesh you can warp and edit.

    python lens.py                          # all lenses in lenses/ + colour filters in looks/
    python lens.py --camera 1 --no-looks

The 478-point MediaPipe face mesh is tracked on every frame. A lens moves mesh
vertices (in face coordinates, so it follows your head) and the image is
warped to match. Presets: big_eyes, slim, smile, tiny_mouth, alien, long_face.

Edit a lens by dragging mesh vertices with the mouse; nearby vertices follow
with a soft falloff (the brush). Press e to freeze the frame while you edit.

Keys (in the video window or the terminal):
    n / p    next / previous lens          c        cycle colour filter (looks/)
    drag     move mesh vertices            [ / ]    brush smaller / bigger
    e        freeze frame to edit / back   u        undo        r  clear your edits
    w        save lens -> lenses/          g        mesh overlay on / off
    v        before / after                space    snapshot -> out/
    m        mirror on / off               h        help        q  quit
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import facemesh as fm
import ui

CONTROLS = [('drag', 'move mesh vertices'), ('[ / ]', 'brush smaller / bigger'),
            ('e', 'freeze frame to edit / back'), ('u', 'undo'), ('r', 'clear your edits'),
            ('w', 'save lens'), ('n / p', 'next / previous lens'), ('c', 'colour filter'),
            ('g', 'mesh overlay on / off'), ('v', 'before / after'), ('space', 'snapshot'),
            ('m', 'mirror'), ('h', 'show / hide controls'), ('q', 'quit')]
PICK_PX = 18            # how close a click must be to a vertex



class App:
    def __init__(self, args):
        self.args = args
        fm.write_presets()
        order = list(fm.PRESETS)
        paths = sorted(fm.LENS_DIR.glob('*.json'),
                       key=lambda p: (order.index(p.stem) if p.stem in order else len(order), p.stem))
        self.lenses = [fm.load_lens(p) for p in paths]
        self.li = 0
        self.grader, self.looks, self.ci = None, [], -1      # ci = -1: no colour filter
        if not args.no_looks:
            looks = sorted((fm.HERE / 'looks').glob('*.json'))
            if looks:
                import photofilter as pf
                import live
                self.looks = [pf.load_filter(p) for p in looks]
                self.grader = live.Grader(self.looks, ({}, {}), 2.0, .6)
                self._live = live
        self.tracker = fm.FaceTracker()
        self.mirror = not args.no_mirror
        self.mesh, self.frozen, self.before = True, False, False
        self.controls = ui.Controls(CONTROLS)
        self.brush = .15                    # falloff radius, face units (eye distance = 1)
        self.frame = self.pts = None
        self.drag = None                    # (vertex, last mouse position)
        self.hover = None
        self.undo = []
        self.message, self.message_until = '', 0.

    @property
    def lens(self):
        return self.lenses[self.li]

    def say(self, text, secs=2.5):
        self.message, self.message_until = text, time.time() + secs
        print(text)

    # --- editing -----------------------------------------------------------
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

    def save(self):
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

    # --- frame -------------------------------------------------------------
    def render(self, frame, pts):
        out = frame
        dst = None
        if pts is not None and not self.before:
            dst = fm.apply_lens(pts, self.lens)
            out = fm.warp(frame, pts, dst)
        if self.grader is not None and self.ci >= 0 and self.grader.table is not None and not self.before:
            out = self._live.apply_table(out, self.grader.table)
        return out, dst

    def overlay(self, out, dst, fps):
        shown = out.copy()
        if dst is not None and self.mesh:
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
        look = self.looks[self.ci]['name'] if self.ci >= 0 else 'none'
        edited = ' *' if np.abs(self.lens['offsets']).max() > 0 else ''
        status = (f"lens {self.lens['name']}{edited} ({self.li + 1}/{len(self.lenses)})   colour {look}"
                  f"   brush {self.brush:.2f}{'   FROZEN (e)' if self.frozen else ''}"
                  f"{'   BEFORE' if self.before else ''}   {fps:.0f} fps")
        ui.label(shown, status, 24)
        y = 50
        if self.pts is None:
            ui.label(shown, 'no face found', y); y += 24
        if time.time() < self.message_until:
            ui.label(shown, self.message, y); y += 24
        self.controls.draw(shown)
        return shown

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
        win = 'face lens'
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)
        keys = ui.Keys()
        print('keys work in the video window or in this terminal (q: quit)')
        fps, t_prev = 0., time.time()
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
            out, dst = self.render(self.frame, self.pts)
            now = time.time()
            fps = .9 * fps + .1 / max(now - t_prev, 1e-6)
            t_prev = now
            cv2.imshow(win, self.overlay(out, dst, fps))

            key = keys.wait(1)
            if key in (ord('q'), 27):
                break
            elif key in (ord('n'), ord('p')):
                self.li = (self.li + (1 if key == ord('n') else -1)) % len(self.lenses)
                self.undo.clear()
            elif key == ord('c'):
                if not self.looks:
                    self.say('no colour filters in looks/ (make some with make_filter.py)')
                else:
                    self.ci = (self.ci + 2) % (len(self.looks) + 1) - 1
                    if self.ci >= 0:
                        self.grader.index = self.ci
                        self.grader.changed(refit=True)
            elif key in (ord('['), ord(']')):
                self.brush = float(np.clip(self.brush * (1.25 if key == ord(']') else .8), .03, 1.5))
            elif key == ord('e'):
                self.frozen = not self.frozen and self.pts is not None
                self.say('frozen: drag vertices, e to go live' if self.frozen else 'live')
            elif key == ord('u'):
                if self.undo:
                    self.lens['offsets'][:] = self.undo.pop()
            elif key == ord('r'):
                self.undo.append(self.lens['offsets'].copy())
                self.lens['offsets'][:] = 0
                self.say('edits cleared (u to undo)')
            elif key == ord('w'):
                self.save()
            elif key == ord('g'):
                self.mesh = not self.mesh
                self.say(f"mesh overlay {'on' if self.mesh else 'off'}")
            elif key == ord('v'):
                self.before = not self.before
                self.say('before' if self.before else 'after')
            elif key == ord('m'):
                self.mirror = not self.mirror
                self.say(f"mirror {'on' if self.mirror else 'off'}")
            elif key == ord('h'):
                self.controls.toggle()
            elif key == ord(' '):
                dst_dir = Path(self.args.outdir)
                dst_dir.mkdir(parents=True, exist_ok=True)
                path = dst_dir / f"lens_{self.lens['name']}_{time.strftime('%Y%m%d-%H%M%S')}.jpg"
                cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                self.say(f'saved {path}')
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        keys.close()
        cap.release()
        self.tracker.close()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--camera', type=int, default=0, help='camera index (default 0)')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--no-mirror', action='store_true', help="don't mirror the preview")
    ap.add_argument('--no-looks', action='store_true', help="don't load colour filters from looks/")
    ap.add_argument('-o', '--outdir', default=str(fm.HERE / 'out'))
    App(ap.parse_args()).run()


if __name__ == '__main__':
    main()
