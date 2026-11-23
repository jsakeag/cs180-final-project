"""Shared UI for the OpenCV apps: keys from the window *or* the terminal,
labels, and a collapsible controls panel.

Keys: on macOS an OpenCV window opened by a terminal-launched Python often never
gets keyboard focus, so keypresses land in the terminal instead. This reads
both: cv2.waitKey for the window, plus the terminal (unbuffered, no echo).
"""
import atexit
import os
import queue
import sys
import threading

import cv2


class Keys:
    def __init__(self):
        self.q = queue.Queue()
        self.fd = None
        self.old = None
        if sys.stdin.isatty():
            try:
                import termios
                import tty
                self.fd = sys.stdin.fileno()
                self.old = termios.tcgetattr(self.fd)
                tty.setcbreak(self.fd)          # no line buffering or echo; ctrl-c still works
                atexit.register(self.close)     # restore the terminal however the app exits
                threading.Thread(target=self._read, daemon=True).start()
            except Exception:                   # not a real terminal (e.g. Windows): window keys only
                self.fd = None

    def _read(self):
        while True:
            try:
                ch = os.read(self.fd, 1)
            except OSError:
                return
            if not ch:
                return
            self.q.put(ch[0])

    def wait(self, ms=1):
        """Like cv2.waitKey(ms) & 0xFF: a key code, or -1 if none."""
        k = cv2.waitKey(ms)
        if k != -1 and (k & 0xFF) != 255:
            return k & 0xFF
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return -1

    def close(self):
        if self.fd is not None and self.old is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
            self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------
# On-screen text
# --------------------------------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _shade(img, x0, y0, x1, y1, k=.35):
    x0, y0 = max(int(x0), 0), max(int(y0), 0)
    x1, y1 = min(int(x1), img.shape[1]), min(int(y1), img.shape[0])
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * k).astype(img.dtype)


def label(img, text, y, x=12, scale=.55):
    """White text on a dark box (outlined text misaligns with OpenCV 5's fonts)."""
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    _shade(img, x - 4, y - h - 5, x + w + 4, y + base + 3)
    cv2.putText(img, text, (x, y), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)


class Controls:
    """Collapsible controls panel in the bottom-left corner. Toggle with
    toggle() (bind it to a key) or click(x, y) from a mouse callback."""

    def __init__(self, rows, title='Controls', open=True, scale=.5):
        self.rows, self.title, self.open, self.scale = rows, title, open, scale
        self.rect = (0, 0, 0, 0)

    def toggle(self):
        self.open = not self.open

    def click(self, x, y):
        """True if (x, y) hit the panel (and it was toggled)."""
        x0, y0, x1, y1 = self.rect
        if x0 <= x < x1 and y0 <= y < y1:
            self.toggle()
            return True
        return False

    def draw(self, img, margin=12):
        s, lh = self.scale, int(26 * self.scale + 10)
        if not self.open:
            text = f'h  {self.title.lower()}  +'
            (w, h), _ = cv2.getTextSize(text, FONT, s, 1)
            x0, y1 = margin, img.shape[0] - margin
            self.rect = (x0, y1 - lh - 4, x0 + w + 16, y1)
            _shade(img, *self.rect)
            cv2.putText(img, text, (x0 + 8, y1 - 10), FONT, s, (255, 255, 255), 1, cv2.LINE_AA)
            return
        kw = max(cv2.getTextSize(k, FONT, s, 1)[0][0] for k, _ in self.rows) + 18
        aw = max(cv2.getTextSize(a, FONT, s, 1)[0][0] for _, a in self.rows)
        head = f'{self.title}   (h or click to hide)'
        w = max(kw + aw, cv2.getTextSize(head, FONT, s, 1)[0][0]) + 20
        hgt = lh * (len(self.rows) + 1) + 12
        x0, y1 = margin, img.shape[0] - margin
        y0 = y1 - hgt
        self.rect = (x0, y0, x0 + w, y1)
        _shade(img, *self.rect, k=.25)
        y = y0 + lh
        cv2.putText(img, head, (x0 + 10, y), FONT, s, (120, 220, 255), 1, cv2.LINE_AA)
        for k, a in self.rows:
            y += lh
            cv2.putText(img, k, (x0 + 10, y), FONT, s, (120, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(img, a, (x0 + 10 + kw, y), FONT, s, (255, 255, 255), 1, cv2.LINE_AA)
