"""Train and compare the digit recognisers (template matching, HOG+SVM, CNN) and the
printed/handwritten classifiers on the extracted cells. Writes models/ and results/recognition.*

  python scripts/train.py --val     # model selection: every 5th training puzzle is held out
  python scripts/train.py           # final models on all training puzzles, evaluated on the test set
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sudoku import dataset  # noqa: E402
from sudoku import recognizers as R  # noqa: E402

EPOCHS = 12
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")


def load(splits, suffix=""):
    parts = [np.load(os.path.join(DATA, f"cells_{s}{suffix}.npz")) for s in splits]
    out = {}
    offset = 0
    for d in parts:
        for k in ("digits", "present", "colour", "label", "kind"):
            out.setdefault(k, []).append(d[k])
        out.setdefault("img", []).append(d["img"] + offset)
        offset += int(d["n_images"])
    return {k: np.concatenate(v) for k, v in out.items()}


def evaluate(name, model, test, log):
    pres, lab, kind = test["present"], test["label"], test["kind"]
    dig = pres & (lab > 0)
    t0 = time.time()
    pred = np.zeros(len(lab), int)
    if pres.any():
        pred[pres] = model.predict_proba(test["digits"][pres]).argmax(1) + 1
    ms = 1000 * (time.time() - t0) / max(1, pres.sum())
    cell_ok = pred == lab
    grids = [cell_ok[test["img"] == i].all() for i in np.unique(test["img"])]
    r = dict(method=name,
             digit_acc=float((pred[dig] == lab[dig]).mean()),
             printed_acc=float((pred[dig & (kind == 1)] == lab[dig & (kind == 1)]).mean()),
             handwritten_acc=float((pred[dig & (kind == 2)] == lab[dig & (kind == 2)]).mean())
             if (dig & (kind == 2)).any() else None,
             cell_acc=float(cell_ok.mean()),
             grid_acc=float(np.mean(grids)),
             ms_per_digit=ms)
    log(f"{name:16s} digit {r['digit_acc']:.4f}  printed {r['printed_acc']:.4f}  "
        f"hand {r['handwritten_acc'] if r['handwritten_acc'] is None else round(r['handwritten_acc'], 4)}  "
        f"cell {r['cell_acc']:.4f}  grid {r['grid_acc']:.3f}  {ms:.3f} ms/digit")
    return r


def fit_timed(model, *data):
    t = time.time()
    model.fit(*data)
    return model, time.time() - t


def puzzle_names(splits):
    """File name of every image index produced by load(splits)."""
    return np.array([os.path.basename(p) for s in splits for p in dataset.split(s)])


def validate(epoch_list=(12, 24)):
    """Choose the number of CNN epochs on held-out *training* puzzles. The split is by puzzle, since
    the v2 and the mixed photo of a puzzle share the same printed digits."""
    from joblib import Parallel, delayed
    splits = ["v2_train", "v2_mixed_train"]
    data = load(splits)
    name = puzzle_names(splits)[data["img"]]
    held = np.isin(name, np.unique(name)[::5])
    m = data["present"] & (data["label"] > 0)
    tr, va = m & ~held, m & held
    fitted = Parallel(n_jobs=len(epoch_list))(
        delayed(fit_timed)(R.CNN(epochs=e), *(data[k][tr] for k in ("digits", "label", "kind", "colour")))
        for e in epoch_list)
    rows = []
    for e, (cnn, sec) in zip(epoch_list, fitted):
        pred, y, kind = cnn.predict(data["digits"][va]), data["label"][va], data["kind"][va]
        hand = cnn.kind_proba(data["digits"][va], data["colour"][va]) > 0.5
        rows.append(dict(epochs=e, n=int(va.sum()), printed_acc=float((pred == y)[kind == 1].mean()),
                         handwritten_acc=float((pred == y)[kind == 2].mean()),
                         kind_acc=float((hand == (kind == 2)).mean()), fit_seconds=sec))
        print(rows[-1], flush=True)
    with open(os.path.join(RES, "validation.json"), "w") as f:
        json.dump(rows, f, indent=2)


def main():
    suffix = "_dw" if "--dewarp" in sys.argv else ""
    os.makedirs(RES, exist_ok=True)
    os.makedirs(R.MODEL_DIR, exist_ok=True)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    train = load(["v2_train", "v2_mixed_train"], suffix)
    tests = {"v2_test (printed)": load(["v2_test"], suffix),
             "v2_mixed_test (printed+handwritten)": load(["v2_mixed_test"], suffix)}
    m = train["present"] & (train["label"] > 0)
    X, y, K, C = train["digits"][m], train["label"][m], train["kind"][m], train["colour"][m]
    log(f"training digits: {len(X)} (printed {np.sum(K == 1)}, handwritten {np.sum(K == 2)})")

    from joblib import Parallel, delayed
    tm_font, tm_train = R.TemplateMatcher("font").fit(), R.TemplateMatcher("train", k=10).fit(X, y)
    # the SVMs are single-threaded: train both next to the CNN
    (svm, t_svm), (ksvm, t_kind), (cnn, t_cnn) = Parallel(n_jobs=3)(
        [delayed(fit_timed)(R.HogSvm(), X, y), delayed(fit_timed)(R.KindSvm(), X, C, K),
         delayed(fit_timed)(R.CNN(epochs=EPOCHS), X, y, K, C)])
    log(f"template_font: {len(tm_font.L)} templates; fit times: hog_svm {t_svm:.0f}s "
        f"({len(svm.clf.support_)} support vectors), kind svm {t_kind:.0f}s, cnn {t_cnn:.0f}s ({EPOCHS} epochs)")
    models = [tm_font, tm_train, svm, cnn]
    cnn.save(os.path.join(R.MODEL_DIR, "cnn.pt"))
    R.save_pickle(svm, "hog_svm.pkl")
    R.save_pickle(tm_train, "template_train.pkl")
    R.save_pickle(ksvm, "kind_svm.pkl")

    results = {}
    for tname, test in tests.items():
        log(f"\n== {tname}: {len(np.unique(test['img']))} grids, "
            f"{np.sum(test['present'] & (test['label'] > 0))} detected digits")
        results[tname] = [evaluate(mm.name, mm, test, log) for mm in models]

    # printed vs handwritten on the mixed test set
    test = tests["v2_mixed_test (printed+handwritten)"]
    m = test["present"] & (test["label"] > 0)
    truth = test["kind"][m] == 2
    kres = {}
    for name, p in (("hog+colour svm", ksvm.predict_proba(test["digits"][m], test["colour"][m])),
                    ("cnn kind head", cnn.kind_proba(test["digits"][m], test["colour"][m]))):
        acc = float(((p > 0.5) == truth).mean())
        kres[name] = acc
        log(f"kind classifier {name:16s} acc {acc:.4f}")
    results["kind"] = kres
    with open(os.path.join(RES, f"recognition{suffix}.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(RES, f"recognition{suffix}.txt"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    validate() if "--val" in sys.argv else main()
