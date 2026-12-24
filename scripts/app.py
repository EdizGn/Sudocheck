"""Real-time AR Sudoku solver / answer checker.

  python scripts/app.py                      # webcam 0
  python scripts/app.py --source video.mp4   # a video file
  python scripts/app.py --source photo.jpg   # a single photo (result is saved)

Keys: q / ESC quit, m switch mode (solve / check / both), p show the processing stages,
space freeze, r forget the current puzzle, d toggle dewarping, s save a frame.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sudoku.cells import cell_features  # noqa: E402
from sudoku.imgio import imread, imwrite  # noqa: E402
from sudoku.pipeline import SudokuReader, draw_overlay, render_digits  # noqa: E402
from sudoku.solver import CORRECT, WRONG  # noqa: E402
from sudoku.tracking import LiveTracker  # noqa: E402

MODES = ["both", "solve", "check"]
WINDOW = "Sudoku AR"


def overlay(frame, res, mode):
    return draw_overlay(frame, res, show_solution=mode in ("both", "solve"),
                        show_check=mode in ("both", "check"))


def hud(img, text, y=28, col=(255, 255, 255)):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)


def stage_panel(res, height):
    """Rectified grid, its binary image and the digits read, stacked at the frame height."""
    if res.rect is None:
        return np.zeros((height, height // 3 - 16, 3), np.uint8)
    binary = cv2.cvtColor(cell_features(res.rect)[3], cv2.COLOR_GRAY2BGR)
    tiles = []
    for img, name in ((res.rect, "1 rectified"), (binary, "2 binary"), (render_digits(res), "3 read (blue: hand)")):
        side = height // 3 - 16
        bar = np.full((16, side, 3), 60, np.uint8)
        cv2.putText(bar, name, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        tiles += [bar, cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)]
    panel = np.vstack(tiles)
    return cv2.copyMakeBorder(panel, 0, height - panel.shape[0], 0, 0, cv2.BORDER_CONSTANT)


def status(res):
    """One line for the user: what the system currently knows about the puzzle."""
    if not res.found:
        return "no grid", (0, 0, 255)
    if res.solution is None:
        return "grid found, reading...", (0, 200, 255)
    if not res.unique:
        return "several solutions fit: a printed digit is missing", (0, 200, 255)
    good, bad = int((res.check == CORRECT).sum()), int((res.check == WRONG).sum())
    return f"solved | answers: {good} correct, {bad} wrong", (0, 255, 0) if bad == 0 else (0, 0, 255)


def run_image(path, reader, mode, out):
    img = imread(path)
    res = reader.read(img)
    vis = overlay(img, res, mode)
    text, col = status(res)
    hud(vis, text, col=col)
    out = out or os.path.splitext(path)[0] + "_ar.jpg"
    imwrite(out, vis)
    print("saved", out, {k: round(v * 1000, 1) for k, v in res.times.items()})
    if res.digits is not None:
        print("read:\n", res.digits, "\nsolution:\n", res.solution)


def run_stream(source, reader, mode, save, show=True, read_every=5, stats=None):
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        sys.exit(f"cannot open {source}")
    writer, stages, paused, frame, vis = None, False, False, None, None
    tracker = LiveTracker(reader, read_every=read_every)
    fps, ms, solved = 0.0, [], 0
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            res = tracker.process(frame)
            vis = overlay(frame, res, mode)
            dt = time.perf_counter() - t0          # detection + reading + drawing, no display
            ms.append(1000 * dt)
            solved += bool(res.found and res.solution is not None and res.unique)
            fps = 0.9 * fps + 0.1 / dt if fps else 1 / dt
            hud(vis, f"FPS {fps:4.1f}  mode {mode}  dewarp {'on' if reader.dewarp is True else 'off'}")
            text, col = status(res)
            hud(vis, text, 56, col)
            if save:
                if writer is None:
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
                writer.write(vis)
        if not show:
            continue
        cv2.imshow(WINDOW, np.hstack([vis, stage_panel(res, vis.shape[0])]) if stages else vis)
        key = cv2.waitKey(30 if paused else 1) & 0xFF
        if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("m"):
            mode = MODES[(MODES.index(mode) + 1) % 3]
        if key == ord("d"):
            reader.dewarp = reader.dewarp is not True
        if key == ord("p"):
            stages = not stages
        if key == ord("r"):
            tracker.reset()
        if key == ord(" "):
            paused = not paused
        if key == ord("s"):
            imwrite(os.path.join(ROOT, "results", f"frame_{int(time.time())}.jpg"), vis)
    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    if ms:
        out = dict(source=os.path.basename(str(source)), frames=len(ms), mean_ms=float(np.mean(ms)),
                   median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                   mean_fps=1000 / float(np.mean(ms)), frames_with_solution=solved / len(ms))
        print(json.dumps(out, indent=2))
        if stats:
            with open(stats, "w") as f:
                json.dump(out, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--mode", default="both", choices=MODES)
    ap.add_argument("--recognizer", default="cnn", choices=["cnn", "hog_svm", "template_train", "template_font"])
    ap.add_argument("--dewarp", default=None, choices=["auto", "on", "off"],
                    help="curved-page correction (default: auto for photos, off for video)")
    ap.add_argument("--save", default=None, help="output video (stream) or image path")
    ap.add_argument("--no-show", action="store_true", help="do not open a window (batch processing)")
    ap.add_argument("--stats", default=None, help="write the timing summary of a stream to this json file")
    a = ap.parse_args()
    is_image = os.path.splitext(a.source)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp")
    dw = a.dewarp or ("auto" if is_image else "off")
    reader = SudokuReader(a.recognizer, dewarp={"auto": "auto", "on": True, "off": False}[dw],
                          detect_method="auto" if is_image else "contour",
                          max_side=1000 if is_image else 640, try_rotations=True)
    if is_image:
        run_image(a.source, reader, a.mode, a.save)
    else:
        run_stream(a.source, reader, a.mode, a.save, show=not a.no_show, stats=a.stats)


if __name__ == "__main__":
    main()
