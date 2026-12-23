"""Compare preprocessing (illumination correction x thresholding) and grid detection methods
(contour / Hough / auto) against the ground-truth outlines of the 200 dataset images.
Writes results/grid_detection.json and .md"""
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sudoku import dataset, grid as G, preprocess as pp  # noqa: E402
from sudoku.imgio import imread  # noqa: E402

ILLUM = ["none", "divide", "tophat", "clahe"]
THRESH = ["otsu", "adaptive_mean", "adaptive_gaussian", "sauvola"]


def corner_error(q, gt):
    """Mean corner distance as a percentage of the ground-truth grid diagonal."""
    q, gt = G.order_corners(q), G.order_corners(gt)
    diag = np.linalg.norm(gt[0] - gt[2])
    return float(np.mean(np.linalg.norm(q - gt, axis=1)) / diag * 100)


def main():
    gt = dataset.outlines()
    paths = [p for p in dataset.split("v2_train") + dataset.split("v2_test") if os.path.basename(p) in gt]
    imgs = [(os.path.basename(p), G.resize_max(imread(p), 1000)) for p in paths]
    rows = []
    for il in ILLUM:
        for th in THRESH:
            stats = {m: dict(ok=0, err=[], t=0.0) for m in ("contour", "hough", "auto")}
            t_pre = 0.0
            for name, (small, s) in imgs:
                g = gt[name] * s
                t0 = time.perf_counter()
                _, b = pp.preprocess(small, illum=il, thresh=th)
                t_pre += time.perf_counter() - t0
                res = {}
                for m, fn in (("contour", G.contour_candidates), ("hough", G.hough_candidates)):
                    t0 = time.perf_counter()
                    cands = fn(b)
                    scored = []
                    for q in cands:
                        wb = cv2.warpPerspective(b, G.homography(q), (G.WARP, G.WARP), flags=cv2.INTER_NEAREST)
                        scored.append((G.gridness(wb), q))
                    stats[m]["t"] += time.perf_counter() - t0
                    res[m] = scored
                res["auto"] = res["contour"] + res["hough"]
                stats["auto"]["t"] += 0
                for m in ("contour", "hough", "auto"):
                    best = G.select_candidate(res[m])
                    if best is None:
                        continue
                    q = best[1]
                    if G.quad_iou(q, g) > 0.9:
                        stats[m]["ok"] += 1
                        stats[m]["err"].append(corner_error(q, g))
            n = len(imgs)
            for m in ("contour", "hough", "auto"):
                t = stats[m]["t"] if m != "auto" else stats["contour"]["t"] + stats["hough"]["t"]
                r = dict(illumination=il, threshold=th, method=m, detection_rate=stats[m]["ok"] / n,
                         corner_error_pct=float(np.mean(stats[m]["err"])) if stats[m]["err"] else None,
                         ms_per_image=1000 * (t + t_pre) / n)
                rows.append(r)
                print(f"{il:7s} {th:18s} {m:8s} rate {r['detection_rate']:.3f} "
                      f"err {r['corner_error_pct'] or 0:.2f}% {r['ms_per_image']:.0f} ms", flush=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "grid_detection.json"), "w") as f:
        json.dump(dict(n_images=len(imgs), rows=rows), f, indent=2)
    with open(os.path.join(ROOT, "results", "grid_detection.md"), "w") as f:
        f.write(f"Grid detection on {len(imgs)} images (success = IoU with ground truth > 0.9)\n\n")
        f.write("| illumination | threshold | contour | Hough | auto (both) | auto corner err. | auto ms |\n|---|---|---|---|---|---|---|\n")
        for il in ILLUM:
            for th in THRESH:
                rr = {r["method"]: r for r in rows if r["illumination"] == il and r["threshold"] == th}
                f.write(f"| {il} | {th} | {rr['contour']['detection_rate']:.1%} | {rr['hough']['detection_rate']:.1%} | "
                        f"{rr['auto']['detection_rate']:.1%} | {rr['auto']['corner_error_pct'] or 0:.2f}% | "
                        f"{rr['auto']['ms_per_image']:.0f} |\n")


if __name__ == "__main__":
    main()
