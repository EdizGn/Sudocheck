"""Pipeline stages for one or more photos, saved as a figure:
original + detected grid | illumination corrected | binary | rectified | read digits | AR result

  python scripts/demo.py path/to/photo.jpg [more.jpg ...] [--dewarp]
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sudoku import grid as G  # noqa: E402
from sudoku import preprocess as pp  # noqa: E402
from sudoku.imgio import imread, imwrite  # noqa: E402
from sudoku.pipeline import SudokuReader, draw_overlay, render_digits  # noqa: E402

H = 360


def tile(img, title):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = H / img.shape[0]
    t = cv2.resize(img, (int(img.shape[1] * s), H), interpolation=cv2.INTER_AREA)
    bar = np.full((30, t.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, t])


def stages(img, reader):
    res = reader.read(img)
    small, s = pp.resize_max(img, 1000)
    corr, binary = pp.preprocess(small)
    det = img.copy()
    _, dbg = G.detect_grid(img, return_debug=True)
    for name, q in dbg["candidates"]:
        col = (0, 200, 255) if name == "contour" else (255, 0, 200)
        cv2.polylines(det, [np.int32(q / s)], True, col, 2)
    if res.found:
        cv2.polylines(det, [np.int32(res.corners)], True, (0, 220, 0), 4)
    tiles = [tile(det, "1 detection (orange contour, pink Hough, green chosen)"),
             tile(corr, "2 illumination corrected"), tile(binary, "3 adaptive threshold + morphology")]
    if res.found:
        tiles += [tile(res.rect, f"4 rectified (rotation {res.rotation * 90} deg)"),
                  tile(render_digits(res), "5 read: black printed, blue handwritten"),
                  tile(draw_overlay(img, res), "6 AR: solution / answer check")]
    return tiles, res


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    reader = SudokuReader("cnn", dewarp=True if "--dewarp" in sys.argv else "auto")
    for p in args:
        img = imread(p)
        tiles, res = stages(img, reader)
        rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
        w = max(r.shape[1] for r in rows)
        rows = [np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)]) for r in rows]
        out = os.path.join(ROOT, "results", "demo_" + os.path.splitext(os.path.basename(p))[0] + ".jpg")
        imwrite(out, np.vstack(rows))
        print(out, "found" if res.found else "no grid",
              "solved" if res.solution is not None else "not solved",
              {k: round(v * 1000) for k, v in res.times.items()})


if __name__ == "__main__":
    main()
