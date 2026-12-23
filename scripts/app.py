"""Real-time AR Sudoku solver / answer checker.

  python scripts/app.py                      # webcam 0
  python scripts/app.py --source video.mp4   # a video file
  python scripts/app.py --source photo.jpg   # a single photo (result is saved)

Keys: q / ESC quit, m switch mode (solve / check / both), d toggle dewarping, s save a frame.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sudoku import grid as G  # noqa: E402
from sudoku.imgio import imread, imwrite  # noqa: E402
from sudoku.pipeline import SudokuReader, draw_overlay  # noqa: E402

MODES = ["both", "solve", "check"]


def overlay(frame, res, mode):
    return draw_overlay(frame, res, show_solution=mode in ("both", "solve"),
                        show_check=mode in ("both", "check"))


def hud(img, text, y=28, col=(255, 255, 255)):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)


class Stabiliser:
    """Keeps the last good reading so that one bad frame does not make the overlay flicker.
    The grid geometry always comes from the current frame; digits/solution are reused while the
    newly read givens agree with the remembered ones."""

    def __init__(self, keep=20):
        self.keep, self.last, self.age = keep, None, 0

    def fresh(self, every):
        """True when the digits should be read again (no reading yet, or every `every` frames)."""
        return self.last is None or self.age >= every

    def update(self, res):
        if res.found and res.solution is not None:
            if self.last is not None and self.last.solution is not None:
                same = (res.givens == self.last.givens).mean()
                if same < 0.9:
                    self.last = None
            self.last, self.age = res, 0
            return res
        self.age += 1
        if self.age > self.keep:
            self.last = None
        if res.found and self.last is not None:
            # reuse the remembered reading on the current geometry (same orientation assumed)
            k = (self.last.rotation - res.rotation) % 4
            res.points = np.ascontiguousarray(np.rot90(res.points, k, axes=(0, 1)))
            for f in ("digits", "kind", "givens", "solution", "check"):
                setattr(res, f, getattr(self.last, f))
        return res


def run_image(path, reader, mode, out):
    img = imread(path)
    res = reader.read(img)
    vis = overlay(img, res, mode)
    hud(vis, "grid found" if res.found else "no grid", col=(0, 255, 0) if res.found else (0, 0, 255))
    out = out or os.path.splitext(path)[0] + "_ar.jpg"
    imwrite(out, vis)
    print("saved", out, {k: round(v * 1000, 1) for k, v in res.times.items()})
    if res.digits is not None:
        print("read:\n", res.digits, "\nsolution:\n", res.solution)


def run_stream(source, reader, mode, save, show=True, read_every=5):
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        sys.exit(f"cannot open {source}")
    writer = None
    stab = Stabiliser()
    fps, t_prev = 0.0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # full digit reading only every few frames; in between the grid is just tracked and the
        # remembered reading is drawn on the new geometry
        if stab.fresh(read_every):
            res = reader.read(frame)
        else:
            res = reader.locate(frame, stab.last.rotation)
        res = stab.update(res)
        vis = overlay(frame, res, mode)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1 / max(now - t_prev, 1e-6)
        t_prev = now
        hud(vis, f"FPS {fps:4.1f}  mode {mode}  dewarp {'on' if reader.dewarp is True else 'off'}")
        if res.found and res.solution is None:
            hud(vis, "reading...", 56, (0, 200, 255))
        if save:
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            writer.write(vis)
        if not show:
            continue
        cv2.imshow("Sudoku AR", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("m"):
            mode = MODES[(MODES.index(mode) + 1) % 3]
        if key == ord("d"):
            reader.dewarp = reader.dewarp is not True
        if key == ord("s"):
            imwrite(os.path.join(ROOT, "results", f"frame_{int(time.time())}.jpg"), vis)
    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--mode", default="both", choices=MODES)
    ap.add_argument("--recognizer", default="cnn", choices=["cnn", "hog_svm", "template_train", "template_font"])
    ap.add_argument("--dewarp", default=None, choices=["auto", "on", "off"],
                    help="curved-page correction (default: auto for photos, off for video)")
    ap.add_argument("--save", default=None, help="output video (stream) or image path")
    ap.add_argument("--no-show", action="store_true", help="do not open a window (batch processing)")
    a = ap.parse_args()
    is_image = os.path.splitext(a.source)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp")
    dw = a.dewarp or ("auto" if is_image else "off")
    reader = SudokuReader(a.recognizer, dewarp={"auto": "auto", "on": True, "off": False}[dw],
                          detect_method="auto" if is_image else "contour",
                          max_side=1000 if is_image else 640, try_rotations=True)
    if is_image:
        run_image(a.source, reader, a.mode, a.save)
    else:
        run_stream(a.source, reader, a.mode, a.save, show=not a.no_show)


if __name__ == "__main__":
    main()
