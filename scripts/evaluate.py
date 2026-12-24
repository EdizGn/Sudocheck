"""End-to-end evaluation on the test splits: grid detection rate, cell accuracy, full-grid
accuracy, printed/handwritten accuracy, solving rate, answer verification and speed (FPS).
Writes results/end_to_end.json / .md"""
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sudoku import dataset, grid as G  # noqa: E402
from sudoku.imgio import imread  # noqa: E402
from sudoku.pipeline import SudokuReader  # noqa: E402
from sudoku.solver import solve  # noqa: E402

RES = os.path.join(ROOT, "results")


def natural_paths():
    d = os.path.join(dataset.ROOT, "mixed_natural")
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".jpg") and os.path.exists(os.path.join(d, f[:-4] + ".dat"))]


def run_set(reader, paths, gt):
    n = len(paths)
    found = cells = grids = kind_ok = kind_n = solved = 0
    rows = []
    for p in paths:
        lab, kind = dataset.labels(p)
        img = imread(p)
        res = reader.read(img)
        name = os.path.basename(p)
        det_ok = res.found
        g = gt.get(name)
        if res.found and g is not None and imread(os.path.join(dataset.ROOT, "images", name)).shape == img.shape:
            det_ok = G.quad_iou(res.corners, g) > 0.9
        found += det_ok
        if not res.found:
            rows.append(dict(name=name, found=False))
            continue
        ok = res.digits == lab
        cells += ok.sum()
        grids += ok.all()
        m = lab > 0
        if (kind == 1).any():   # mixed_natural has no printed/handwritten labels
            kind_ok += (res.kind[m] == kind[m]).sum()
            kind_n += m.sum()
        # the reference solution: a complete label grid is the solution itself, otherwise
        # solve the ground-truth printed digits
        ref = lab if (lab > 0).all() else solve(np.where(kind == 1, lab, 0))
        good = res.solution is not None and ref is not None and (res.solution == ref).all()
        solved += good
        rows.append(dict(name=name, found=True, cell_acc=float(ok.mean()), solved=bool(good),
                         rotation=res.rotation, ms=1000 * res.times["total"]))
    return dict(n=n, detection_rate=found / n, cell_acc=cells / (81 * n), grid_acc=grids / n,
                kind_acc=kind_ok / kind_n if kind_n else float("nan"), solve_rate=solved / n), rows


def verification_test(reader, paths, rng):
    """Answer checking with planted mistakes: on the rectified mixed images two handwritten
    cells holding different digits are swapped (both become wrong answers), three times per image.
    Measures how well the system flags wrong vs correct handwritten answers."""
    tp = fp = tn = fn = 0
    full = np.float32([[0, 0], [G.WARP - 1, 0], [G.WARP - 1, G.WARP - 1], [0, G.WARP - 1]])
    for p in paths:
        lab, kind = dataset.labels(p)
        res = reader.read(imread(p))
        if not res.found:
            continue
        rect = res.rect.copy()
        hand = list(zip(*np.nonzero(kind == 2)))
        if len(hand) < 6:
            continue
        wrong = np.zeros((9, 9), bool)
        cell = G.WARP // 9
        for _ in range(3):
            for _ in range(50):
                a, b = rng.choice(len(hand), 2, replace=False)
                (r1, c1), (r2, c2) = hand[a], hand[b]
                if lab[r1, c1] != lab[r2, c2] and not wrong[r1, c1] and not wrong[r2, c2]:
                    break
            A = rect[r1 * cell:(r1 + 1) * cell, c1 * cell:(c1 + 1) * cell].copy()
            rect[r1 * cell:(r1 + 1) * cell, c1 * cell:(c1 + 1) * cell] = rect[r2 * cell:(r2 + 1) * cell, c2 * cell:(c2 + 1) * cell]
            rect[r2 * cell:(r2 + 1) * cell, c2 * cell:(c2 + 1) * cell] = A
            wrong[r1, c1] = wrong[r2, c2] = True
        r2_ = reader.read(rect, corners=full)
        if not r2_.found:
            continue
        # align orientation of the truth with what the reader chose
        k = r2_.rotation
        wrong_k, kind_k = np.rot90(wrong, k), np.rot90(kind, k)
        flagged = r2_.check == -1
        hm = kind_k == 2
        tp += (flagged & wrong_k & hm).sum()
        fn += (~flagged & wrong_k & hm).sum()
        fp += (flagged & ~wrong_k & hm).sum()
        tn += (~flagged & ~wrong_k & hm).sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return dict(planted_errors=int(tp + fn), precision=prec, recall=rec,
                accuracy=(tp + tn) / max(tp + tn + fp + fn, 1),
                f1=2 * prec * rec / max(prec + rec, 1e-9))


def speed(reader, paths, side, track=False):
    """Mean time of a full reading (or, with track=True, of a tracking-only frame)."""
    ts = []
    for p in paths[:30]:
        img = imread(p)
        h, w = img.shape[:2]
        s = side / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        fn = reader.locate if track else reader.read
        fn(img)
        t0 = time.perf_counter()
        fn(img)
        ts.append(time.perf_counter() - t0)
    return dict(frame_side=side, ms=1000 * float(np.mean(ts)), fps=1.0 / float(np.mean(ts)))


def write(out):
    with open(os.path.join(RES, "end_to_end.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    with open(os.path.join(RES, "end_to_end.md"), "w") as f:
        f.write("| recognizer / setting | test set | grid detection | cell acc. | full-grid acc. | printed/hand acc. | solved |\n|---|---|---|---|---|---|---|\n")
        for k, r in out["end_to_end"].items():
            a, b = k.split(" | ")
            kind = "n/a" if r["kind_acc"] != r["kind_acc"] else f"{r['kind_acc']:.2%}"   # nan check
            f.write(f"| {a} | {b} | {r['detection_rate']:.1%} | {r['cell_acc']:.2%} | {r['grid_acc']:.1%} | "
                    f"{kind} | {r['solve_rate']:.1%} |\n")
        if "verification" in out:
            v = out["verification"]
            f.write(f"\nAnswer verification (planted wrong answers: {v['planted_errors']}): precision {v['precision']:.3f}, "
                    f"recall {v['recall']:.3f}, accuracy {v['accuracy']:.3f}, F1 {v['f1']:.3f}\n\n")
        if out.get("speed"):
            f.write("| speed setting | ms / frame | FPS |\n|---|---|---|\n")
            for k, sp in out["speed"].items():
                f.write(f"| {k} | {sp['ms']:.1f} | {sp['fps']:.1f} |\n")


def run_speed(out, sets):
    """Timing; run it alone on an idle machine (python scripts/evaluate.py --speed)."""
    out["speed"] = {}
    vid = SudokuReader("cnn", detect_method="contour", max_side=640, dewarp=False)
    full_ms = speed(vid, sets["v2_test"], 640)
    track = speed(vid, sets["v2_test"], 640, track=True)
    avg = (full_ms["ms"] + 4 * track["ms"]) / 5
    out["speed"]["video 640px: full reading (contour)"] = full_ms
    out["speed"]["video 640px: tracking frame (contour)"] = track
    out["speed"]["video 640px: app average (1 reading + 4 tracking frames)"] = dict(frame_side=640, ms=avg, fps=1000 / avg)
    full = SudokuReader("cnn", detect_method="auto")
    out["speed"]["photo 1000px: full reading (contour + Hough, auto dewarp)"] = speed(full, sets["v2_test"], 1000)
    print("speed", out["speed"], flush=True)


def _single_thread():
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def _run_job(rec, dewarp, paths, gt):
    _single_thread()
    return run_set(SudokuReader(rec, dewarp=dewarp), paths, gt)


def _verification_job(paths):
    _single_thread()
    return verification_test(SudokuReader("cnn"), paths, np.random.default_rng(0))


def main():
    gt = dataset.outlines()
    sets = {"v2_test": dataset.split("v2_test"), "v2_mixed_test": dataset.split("v2_mixed_test"),
            "mixed_natural": natural_paths()}
    path = os.path.join(RES, "end_to_end.json")
    if "--folder" in sys.argv:
        # own photos: every image needs a .dat file next to it (9 lines of 9 digits, 0 = empty,
        # same format as the dataset); results go to results/own_photos.md
        folder = sys.argv[sys.argv.index("--folder") + 1]
        paths = [os.path.join(folder, f) for f in sorted(os.listdir(folder))
                 if f.lower().endswith((".jpg", ".jpeg", ".png")) and os.path.exists(os.path.join(folder, os.path.splitext(f)[0] + ".dat"))]
        r, rows = run_set(SudokuReader("cnn"), paths, {})
        with open(os.path.join(RES, "own_photos.md"), "w") as f:
            f.write(f"{len(paths)} photos: grid found {r['detection_rate']:.1%}, cell accuracy {r['cell_acc']:.2%}, "
                    f"full-grid accuracy {r['grid_acc']:.1%}, solved {r['solve_rate']:.1%}\n\n")
            for row in rows:
                f.write(f"- {row['name']}: " + (f"cells {row['cell_acc']:.1%}, solved {row['solved']}" if row["found"] else "no grid") + "\n")
        print(open(os.path.join(RES, "own_photos.md")).read())
        return
    if "--speed" in sys.argv:
        out = json.load(open(path)) if os.path.exists(path) else {"end_to_end": {}}
        run_speed(out, sets)
        write(out)
        return
    from joblib import Parallel, delayed
    settings = [(rec, "auto") for rec in ("cnn", "hog_svm", "template_train", "template_font")]
    settings += [("cnn", False), ("cnn", True)]      # the default is "auto" (the first cnn setting)
    jobs = [(rec, dw, sname) for rec, dw in settings for sname in sets]
    n_jobs = max(1, (os.cpu_count() or 2) // 2)
    results = Parallel(n_jobs=n_jobs, batch_size=1)(
        [delayed(_run_job)(rec, dw, sets[sname], gt) for rec, dw, sname in jobs]
        + [delayed(_verification_job)(sets["v2_mixed_test"])])
    out = {"end_to_end": {}, "speed": {}, "per_image": {}, "verification": results.pop()}
    for (rec, dw, sname), (r, rows) in zip(jobs, results):
        label = rec if dw == "auto" else f"{rec} dewarp={'always' if dw else 'off'}"
        out["end_to_end"][f"{label} | {sname}"] = r
        print(label, sname, {k: round(v, 4) for k, v in r.items()}, flush=True)
        if label == "cnn":
            out["per_image"][sname] = rows
    print("verification", out["verification"], flush=True)
    if "--no-speed" not in sys.argv:
        run_speed(out, sets)
    write(out)


if __name__ == "__main__":
    main()
