"""Extract normalized cell images + labels from the dataset splits into data/cells_<split>.npz.

Training splits fall back to the ground-truth outline when the detector misses the grid
(so the recognisers see clean labels); test splits use only the detector (end-to-end).

  python scripts/build_cells.py [--dewarp]      # the four splits are processed in parallel
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sudoku import dataset, grid  # noqa: E402
from sudoku.cells import cell_features  # noqa: E402
from sudoku.imgio import imread  # noqa: E402
from sudoku.recognizers import TemplateMatcher  # noqa: E402

OUT = os.path.join(os.path.dirname(dataset.ROOT))
MIN_AGREE = 0.25      # font templates read >= 36% of the digits of every aligned training image and
                      # <= 15% of a misaligned one (chance is 11%)


def aligned_cells(img, corners, labels, matcher, dewarp):
    """Cells of the grid in the rotation that agrees best with the labels, judged by font
    templates (no trained model involved). The pattern of empty cells is not enough for this: it is
    often symmetric, and mixed grids have no empty cell. Returns (agreement, rotation, features).
    Only used to align the labels; at run time the pipeline chooses the rotation itself."""
    rect, _ = grid.rectify(img, corners, dewarp=dewarp)
    best = None
    for k in range(4):
        feats = cell_features(np.ascontiguousarray(np.rot90(rect, k)))
        m = feats[1] & (labels > 0)
        agree = (matcher.predict(feats[0][m]) == labels[m]).mean() if m.any() else 0.0
        if best is None or agree > best[0]:
            best = (agree, k, feats)
    return best


def build(split, training, dewarp=False):
    gt = dataset.outlines()
    paths = dataset.split(split)
    matcher = TemplateMatcher("font").fit()
    D, P, C, Y, K, IMG = [], [], [], [], [], []
    n_gt, rotated, dropped = 0, [], []
    t0 = time.time()
    for idx, p in enumerate(paths):
        img = imread(p)
        name = os.path.basename(p)
        lab, kind = dataset.labels(p)
        q = grid.detect_grid(img)
        best = None if q is None else aligned_cells(img, q, lab.reshape(-1), matcher, dewarp)
        if training and (best is None or best[0] < MIN_AGREE):
            # the detected grid does not match the labels: try the ground-truth outline, and leave
            # the image out if that does not match either (its labels would be wrong)
            g, best = gt.get(name), None
            if g is not None and imread(os.path.join(dataset.ROOT, "images", name)).shape == img.shape:
                best = aligned_cells(img, g, lab.reshape(-1), matcher, dewarp)
                n_gt += best[0] >= MIN_AGREE
            if best is None or best[0] < MIN_AGREE:
                dropped.append(name)
                continue
        if best is None:
            continue
        digits, present, colour, _ = best[2]
        if best[1]:
            rotated.append(name)
        D.append(digits); P.append(present); C.append(colour)
        Y.append(lab.reshape(-1)); K.append(kind.reshape(-1)); IMG.append([idx] * 81)
    out = os.path.join(OUT, f"cells_{split}{'_dw' if dewarp else ''}.npz")
    np.savez_compressed(out, digits=np.concatenate(D), present=np.concatenate(P),
                        colour=np.concatenate(C), label=np.concatenate(Y), kind=np.concatenate(K),
                        img=np.concatenate(IMG), n_images=len(paths))
    print(f"{split}: {len(paths)} images, used {len(D)}, gt outline {n_gt}, rotated {rotated}, "
          f"dropped {dropped}, {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    from joblib import Parallel, delayed
    dw = "--dewarp" in sys.argv
    Parallel(n_jobs=4)(delayed(build)(s, s.endswith("train"), dw)
                       for s in ("v2_train", "v2_mixed_train", "v2_test", "v2_mixed_test"))
