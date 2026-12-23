"""Robustness tests under synthetic lighting, blur, noise, viewing-angle and page-curvature
changes. Ground-truth corners are transformed together with the image.
Writes results/robustness.json, results/robustness.md and results/fig_robustness_*.png"""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sudoku import dataset, grid as G  # noqa: E402
from sudoku.imgio import imread, imwrite  # noqa: E402
from sudoku.pipeline import SudokuReader  # noqa: E402

RES = os.path.join(ROOT, "results")


# ---------------------------------------------------------------- degradations
def _fit_homography(H, w, h):
    """Rescale/translate a homography so the whole warped image fits in a w x h canvas."""
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    t = cv2.perspectiveTransform(c, H).reshape(-1, 2)
    x0, y0 = t.min(0)
    x1, y1 = t.max(0)
    s = min(w / (x1 - x0), h / (y1 - y0))
    A = np.array([[s, 0, -x0 * s + (w - s * (x1 - x0)) / 2], [0, s, -y0 * s + (h - s * (y1 - y0)) / 2], [0, 0, 1]])
    return A @ H


def tilt(img, pts, deg):
    """Camera rotated about the horizontal axis by `deg` (perspective foreshortening)."""
    h, w = img.shape[:2]
    f = max(w, h) * 1.2
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    a = np.deg2rad(deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(a / 3), 0, np.sin(a / 3)], [0, 1, 0], [-np.sin(a / 3), 0, np.cos(a / 3)]])
    H = _fit_homography(K @ Ry @ Rx @ np.linalg.inv(K), w, h)
    out = cv2.warpPerspective(img, H, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(90, 90, 90))
    return out, cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)


def rotate(img, pts, deg):
    h, w = img.shape[:2]
    M = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0), [0, 0, 1]])
    H = _fit_homography(M, w, h)
    out = cv2.warpPerspective(img, H, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(90, 90, 90))
    return out, cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)


def curve(img, pts, amount):
    """Page bending: vertical displacement that grows parabolically from the grid centre, so
    horizontal grid lines become arcs (like a page curling towards the spine)."""
    h, w = img.shape[:2]
    cx = pts[:, 0].mean()
    half = (pts[:, 0].max() - pts[:, 0].min()) / 2
    gh = pts[:, 1].max() - pts[:, 1].min()
    xs = np.arange(w, dtype=np.float32)
    d = amount * gh * ((xs - cx) / half) ** 2          # displacement at column x
    mx = np.tile(xs, (h, 1))
    my = np.arange(h, dtype=np.float32)[:, None] - d[None, :]
    out = cv2.remap(img, mx, my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    new = pts.copy()
    new[:, 1] += amount * gh * ((pts[:, 0] - cx) / half) ** 2
    return out, new


def shadow(img, strength):
    h, w = img.shape[:2]
    xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    edge = 1 / (1 + np.exp(-(xx * 0.8 + yy * 0.6) * 12))       # soft diagonal shadow edge
    m = 1 - strength * edge
    return np.clip(img * m[..., None], 0, 255).astype(np.uint8)


def gradient(img, strength):
    h, w = img.shape[:2]
    xx, yy = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    m = 1 - strength * np.clip(0.6 * xx + 0.4 * yy, 0, 1)
    return np.clip(img * m[..., None], 0, 255).astype(np.uint8)


def brightness(img, gain, gamma=1.0):
    x = (img.astype(np.float32) / 255.0) ** gamma * gain
    return np.clip(x * 255, 0, 255).astype(np.uint8)


def gblur(img, sigma):
    s = sigma * max(img.shape[:2]) / 1000
    return cv2.GaussianBlur(img, (0, 0), s)


def mblur(img, length):
    L = max(3, int(length * max(img.shape[:2]) / 1000))
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1.0 / L
    M = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), 30, 1.0)
    k = cv2.warpAffine(k, M, (L, L))
    return cv2.filter2D(img, -1, k / k.sum())


def noise(img, sigma):
    rng = np.random.default_rng(1)
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


CONDITIONS = [("clean", None, 0)]
CONDITIONS += [("dark", lambda im, p, v: (brightness(im, v, 1.6), p), v) for v in (0.5, 0.3)]
CONDITIONS += [("overexposed", lambda im, p, v: (brightness(im, v, 0.7), p), v) for v in (1.5,)]
CONDITIONS += [("shadow", lambda im, p, v: (shadow(im, v), p), v) for v in (0.4, 0.6, 0.8)]
CONDITIONS += [("gradient", lambda im, p, v: (gradient(im, v), p), v) for v in (0.5, 0.75)]
CONDITIONS += [("gaussian blur sigma", lambda im, p, v: (gblur(im, v), p), v) for v in (1, 2, 3, 4)]
CONDITIONS += [("motion blur px", lambda im, p, v: (mblur(im, v), p), v) for v in (8, 16, 24)]
CONDITIONS += [("noise sigma", lambda im, p, v: (noise(im, v), p), v) for v in (10, 25, 40)]
CONDITIONS += [("tilt deg", tilt, v) for v in (15, 30, 45, 55)]
CONDITIONS += [("in-plane rotation deg", rotate, v) for v in (20, 45, 90)]
CONDITIONS += [("curvature", curve, v) for v in (0.03, 0.06, 0.1)]

LIGHTING = {"dark", "overexposed", "shadow", "gradient"}
GEOMETRY = {"tilt deg", "curvature"}


def evaluate(reader, samples, cond):
    name, fn, v = cond
    det = cells = grids = 0
    for img, pts, lab in samples:
        im, p = (img, pts) if fn is None else fn(img, pts, v)
        res = reader.read(im)
        if not res.found:
            continue
        thr = 0.8 if name == "curvature" else 0.9
        det += G.quad_iou(res.corners, p) > thr
        ok = res.digits == lab
        cells += ok.mean()
        grids += ok.all()
    n = len(samples)
    return dict(detection_rate=det / n, cell_acc=cells / n, grid_acc=grids / n)


def main():
    gt = dataset.outlines()
    samples = []
    for p in dataset.split("v2_test") + dataset.split("v2_mixed_test"):
        name = os.path.basename(p)
        img = imread(p)
        if name in gt and imread(os.path.join(dataset.ROOT, "images", name)).shape == img.shape:
            samples.append((img, gt[name].astype(np.float32), dataset.labels(p)[0]))
    print("samples", len(samples), flush=True)
    os.makedirs(RES, exist_ok=True)
    # one example image per degradation, for the report
    ex_img, ex_pts, _ = samples[0]
    tiles = []
    for cond in CONDITIONS:
        name, fn, v = cond
        im = ex_img if fn is None else fn(ex_img, ex_pts, v)[0]
        t = cv2.resize(im, (320, int(320 * im.shape[0] / im.shape[1])))
        cv2.putText(t, f"{name} {v}" if fn else "clean", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        tiles.append(t[:240])
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    imwrite(os.path.join(RES, "fig_degradations.jpg"),
            np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))

    base = SudokuReader("cnn")
    no_illum = SudokuReader("cnn", illum="none")
    no_dewarp = SudokuReader("cnn", dewarp=False)
    rows = []
    for cond in CONDITIONS:
        name, _, v = cond
        r = dict(condition=name, level=v, **evaluate(base, samples, cond))
        if name in LIGHTING or name == "clean":
            r["no_illum"] = evaluate(no_illum, samples, cond)
        if name in GEOMETRY or name == "clean":
            r["no_dewarp"] = evaluate(no_dewarp, samples, cond)
        rows.append(r)
        print(json.dumps(r), flush=True)
    with open(os.path.join(RES, "robustness.json"), "w") as f:
        json.dump(dict(n_images=len(samples), rows=rows), f, indent=2)
    with open(os.path.join(RES, "robustness.md"), "w") as f:
        f.write(f"Robustness on {len(samples)} test images (CNN recognizer, default settings: "
                "black-hat illumination correction, automatic dewarping)\n\n")
        f.write("| condition | level | grid detection | cell acc. | full-grid acc. | without illum. corr. (det / cell) | without dewarping (det / cell) |\n|---|---|---|---|---|---|---|\n")
        for r in rows:
            ni = f"{r['no_illum']['detection_rate']:.1%} / {r['no_illum']['cell_acc']:.2%}" if "no_illum" in r else ""
            dw = f"{r['no_dewarp']['detection_rate']:.1%} / {r['no_dewarp']['cell_acc']:.2%}" if "no_dewarp" in r else ""
            f.write(f"| {r['condition']} | {r['level']} | {r['detection_rate']:.1%} | {r['cell_acc']:.2%} | "
                    f"{r['grid_acc']:.1%} | {ni} | {dw} |\n")


if __name__ == "__main__":
    main()
