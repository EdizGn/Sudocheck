"""Extract normalized cell images + labels from the dataset splits into data/cells_<split>.npz.

Training splits fall back to the ground-truth outline when the detector misses the grid
(so the recognisers see clean labels); test splits use only the detector (end-to-end)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sudoku import dataset, grid  # noqa: E402
from sudoku.cells import cell_features  # noqa: E402
from sudoku.imgio import imread  # noqa: E402

OUT = os.path.join(os.path.dirname(dataset.ROOT))


def build(split, use_gt_fallback, dewarp=False):
    gt = dataset.outlines()
    paths = dataset.split(split)
    D, P, C, Y, K, IMG = [], [], [], [], [], []
    det_ok, n_gt, n_rot = 0, 0, 0
    t0 = time.time()
    for idx, p in enumerate(paths):
        img = imread(p)
        name = os.path.basename(p)
        q = grid.detect_grid(img)
        g = gt.get(name)
        same_size = g is not None and imread(os.path.join(dataset.ROOT, "images", name)).shape == img.shape
        if q is not None and (g is None or not same_size or grid.quad_iou(q, g) > 0.85):
            det_ok += 1
        elif use_gt_fallback and same_size:
            q = g
            n_gt += 1
        if q is None:
            continue
        rect, _ = grid.rectify(img, q, dewarp=dewarp)
        lab, kind = dataset.labels(p)
        # some photos are rotated by 90/180 degrees w.r.t. the labels: pick the rotation whose
        # empty/non-empty pattern agrees best with the label (only needed to align the labels;
        # at run time the pipeline chooses the rotation from the classifier confidence)
        best = None
        for k in range(4):
            r = np.ascontiguousarray(np.rot90(rect, k))
            feats = cell_features(r)
            agree = (feats[1] == (lab.reshape(-1) > 0)).mean()
            if best is None or agree > best[0]:
                best = (agree, k, feats)
            if k == 0 and agree > 0.97:
                break
        digits, present, colour, _ = best[2]
        n_rot += best[1] != 0
        D.append(digits); P.append(present); C.append(colour)
        Y.append(lab.reshape(-1)); K.append(kind.reshape(-1)); IMG.append([idx] * 81)
    out = os.path.join(OUT, f"cells_{split}{'_dw' if dewarp else ''}.npz")
    np.savez_compressed(out, digits=np.concatenate(D), present=np.concatenate(P),
                        colour=np.concatenate(C), label=np.concatenate(Y), kind=np.concatenate(K),
                        img=np.concatenate(IMG), n_images=len(paths))
    print(f"{split}: {len(paths)} images, detected {det_ok}, gt fallback {n_gt}, "
          f"rotated {n_rot}, {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    dw = "--dewarp" in sys.argv
    for split, fb in (("v2_train", True), ("v2_mixed_train", True), ("v2_test", False), ("v2_mixed_test", False)):
        build(split, fb, dewarp=dw)
