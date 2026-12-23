"""Report figures from the results/*.json files (static PNGs for the written report)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

# reference categorical palette, fixed order (validated: adjacent pairs pass CVD / normal-vision)
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "axes.titlesize": 11, "axes.titlecolor": TEXT,
})


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def bars(ax, groups, series, values, colors, ylabel, ymin=0.0, label_fmt="{:.0%}"):
    n = len(series)
    x = np.arange(len(groups))
    w = 0.8 / n
    for i, (s, c) in enumerate(zip(series, colors)):
        v = np.array(values[i], float)
        b = ax.bar(x + (i - (n - 1) / 2) * w, v - ymin, w * 0.92, bottom=ymin, color=c, label=s)
        if n <= 2:   # direct value labels only when few series
            for rect, val in zip(b, v):
                ax.text(rect.get_x() + rect.get_width() / 2, val + (1 - ymin) * 0.01,
                        label_fmt.format(val), ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x, groups)
    ax.set_ylim(ymin, 1.0 + (1 - ymin) * 0.06)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", visible=False)


def fig_grid():
    d = load("grid_detection.json")
    if d is None:
        return
    rows = d["rows"]
    illums = ["none", "divide", "tophat", "clahe"]
    ths = ["otsu", "adaptive_mean", "adaptive_gaussian", "sauvola"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.5))
    vals = [[next(r["detection_rate"] for r in rows if r["illumination"] == il and r["threshold"] == th
                  and r["method"] == "auto") for th in ths] for il in illums]
    bars(axes[0], ["Otsu (global)", "adaptive mean", "adaptive Gaussian", "Sauvola"],
         ["no correction", "division (closing)", "black-hat", "CLAHE"], vals, [S1, S2, S3, S4],
         "grid detection rate")
    axes[0].set_title(f"Preprocessing: illumination correction x threshold (auto detector, n={d['n_images']})", loc="left")
    axes[0].legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.1))
    combos = [("tophat", "adaptive_mean"), ("none", "adaptive_gaussian")]
    best = [[next(r["detection_rate"] for r in rows if r["illumination"] == il and r["threshold"] == th
                  and r["method"] == m) for il, th in combos] for m in ("contour", "hough", "auto")]
    bars(axes[1], ["contour", "Hough", "contour + Hough"],
         ["black-hat + adaptive mean (default)", "no correction + adaptive Gaussian"],
         np.array(best).T, [S1, S2], "grid detection rate")
    axes[1].set_title("Grid detection method", loc="left")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2)
    fig.tight_layout(h_pad=3)
    fig.savefig(os.path.join(RES, "fig_grid_detection.png"), bbox_inches="tight")
    plt.close(fig)


def fig_recognition():
    d = load("recognition.json")
    if d is None:
        return
    rs = d["v2_mixed_test (printed+handwritten)"]
    names = {"template_font": "template\n(font)", "template_train": "template\n(train means)",
             "hog_svm": "HOG + SVM", "cnn": "CNN"}
    groups = [names[r["method"]] for r in rs]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars(ax, groups, ["printed digits", "handwritten digits"],
         [[r["printed_acc"] for r in rs], [r["handwritten_acc"] for r in rs]], [S1, S2],
         "digit accuracy", ymin=0.0)
    ax.set_title("Digit recognition on the mixed test set (40 grids)", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.15), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_recognition.png"), bbox_inches="tight")
    plt.close(fig)


def fig_robustness():
    d = load("robustness.json")
    if d is None:
        return
    rows = d["rows"]
    clean = rows[0]
    panels = [("shadow", "shadow strength", "no_illum", "without illumination correction"),
              ("gradient", "lighting gradient", "no_illum", "without illumination correction"),
              ("dark", "brightness gain (lower = darker)", "no_illum", "without illumination correction"),
              ("gaussian blur sigma", "Gaussian blur sigma (px @1000)", None, None),
              ("motion blur px", "motion blur length (px @1000)", None, None),
              ("noise sigma", "Gaussian noise sigma", None, None),
              ("tilt deg", "camera tilt (deg)", "no_dewarp", "without dewarping"),
              ("in-plane rotation deg", "in-plane rotation (deg)", None, None),
              ("curvature", "page curvature", "no_dewarp", "without dewarping")]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharey=True)
    for ax, (cond, xlabel, alt, alt_label) in zip(axes.ravel(), panels):
        rr = [r for r in rows if r["condition"] == cond]
        lv = [0 if cond != "dark" else 1.0] + [r["level"] for r in rr]
        main = [clean["cell_acc"]] + [r["cell_acc"] for r in rr]
        det = [clean["detection_rate"]] + [r["detection_rate"] for r in rr]
        ax.plot(lv, main, color=S1, lw=2, marker="o", ms=5, label="cell accuracy")
        ax.plot(lv, det, color=S2, lw=2, marker="s", ms=5, label="grid detection")
        if alt:
            a = [clean[alt]["cell_acc"]] + [r[alt]["cell_acc"] for r in rr]
            ax.plot(lv, a, color=S3, lw=2, marker="^", ms=5, ls="--", label=f"cell acc. {alt_label}")
        if cond == "dark":
            ax.invert_xaxis()
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 1.04)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Robustness to synthetic degradations ({d['n_images']} test images, CNN)", x=0.01, ha="left",
                 color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_robustness.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_grid()
    fig_recognition()
    fig_robustness()
    print("figures written to", RES)
