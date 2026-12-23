"""Helpers for the Wicht & Hennebert Sudoku dataset (https://github.com/wichtounet/sudoku_dataset)."""
import csv
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "sudoku_dataset")


def read_dat(path):
    """Return the 9x9 grid of a .dat file (0 = empty)."""
    with open(path) as f:
        lines = [l.split() for l in f.read().strip().splitlines()]
    rows = [l for l in lines if len(l) == 9 and all(t.isdigit() for t in l)]
    return np.array(rows[-9:], dtype=int)


def split(name):
    """name in v2_train, v2_test, v2_mixed_train, v2_mixed_test. Returns absolute image paths."""
    with open(os.path.join(ROOT, "datasets", name + ".desc")) as f:
        return [os.path.join(ROOT, l.strip()) for l in f if l.strip()]


def outlines():
    """Ground-truth grid corners for the images/ folder, keyed by file name."""
    out = {}
    with open(os.path.join(ROOT, "outlines_sorted.csv")) as f:
        for r in csv.DictReader(f):
            pts = np.array([[float(r[f"p{i}_x"]), float(r[f"p{i}_y"])] for i in range(1, 5)], np.float32)
            out[os.path.basename(r["filepath"])] = pts
    return out


def labels(img_path):
    """Return (digits 9x9, kind 9x9) for an image. kind: 0 empty, 1 printed, 2 handwritten.
    For mixed images the printed cells are the non-zero cells of the original (images/) version."""
    digits = read_dat(img_path[:-4] + ".dat")
    name = os.path.basename(img_path)
    folder = os.path.basename(os.path.dirname(img_path))
    kind = np.where(digits > 0, 1, 0)
    if folder.startswith("mixed"):
        orig = os.path.join(ROOT, "images", name[:-4] + ".dat")
        if os.path.exists(orig):
            printed = read_dat(orig) > 0
            kind = np.where(digits == 0, 0, np.where(printed, 1, 2))
        else:
            kind = np.where(digits > 0, 2, 0)   # unknown split; treated as handwritten
    return digits, kind
