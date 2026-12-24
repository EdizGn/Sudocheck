"""Video evaluation of the live application: last solved reading vs readings fused over frames.

Every test puzzle becomes a simulated hand-held 640x480 video (scripts/make_test_video.py: moving
perspective, zoom, rotation, changing light, a blurred stretch) with sensor noise and short bursts of
motion blur added. Both variants see exactly the same frames and do the same number of readings.
Writes results/video.json / .md

  python scripts/eval_video.py [--puzzles 16] [--frames 100] [--jobs 4]
  python scripts/eval_video.py --split v2_mixed_train      # for development: prints only
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from make_test_video import frames  # noqa: E402

from sudoku import dataset  # noqa: E402

NOISE, BLUR_PX = 12, 9


def degrade(frame, i, rng):
    """Sensor noise on every frame, motion blur on 6 of every 25 frames."""
    if i % 25 >= 19:
        k = np.full((1, BLUR_PX), 1.0 / BLUR_PX, np.float32)
        frame = cv2.filter2D(frame, -1, k if (i // 25) % 2 else k.T)
    return np.clip(frame + rng.normal(0, NOISE, frame.shape), 0, 255).astype(np.uint8)


def run(path, n):
    import torch
    from sudoku.pipeline import SudokuReader
    from sudoku.solver import WRONG
    from sudoku.tracking import LiveTracker, ReadingFusion

    class LastSolved(ReadingFusion):
        """Baseline: every reading that can be solved replaces the previous one."""
        def add(self, res):
            reader.decide(res)
            if self.fused is not None and self.fused.solution is not None and res.solution is None:
                return False
            return super().add(res)

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    lab, kind = dataset.labels(path)          # every answer in the dataset is correct
    reader = SudokuReader("cnn", detect_method="contour", max_side=640, dewarp=False)
    trackers = {"last solved reading": LiveTracker(reader), "fused readings": LiveTracker(reader)}
    trackers["last solved reading"].fusion = LastSolved(reader, decay=0.0)
    out = {k: dict(found=0, solved=0, wrong=0, digits=0, cells=0, false_alarms=0, answers=0) for k in trackers}
    rng = np.random.default_rng(0)
    for i, frame in enumerate(frames(path, n)):
        frame = degrade(frame, i, rng)
        for name, tr in trackers.items():
            res, o = tr.process(frame), out[name]
            if not res.found:
                continue
            o["found"] += 1
            shown = res.solution is not None and res.unique
            o["solved"] += bool(shown and (res.solution == lab).all())
            o["wrong"] += bool(shown and (res.solution != lab).any())
            o["digits"] += int((res.digits == lab).sum())
            o["cells"] += 81
            o["false_alarms"] += int(((res.check == WRONG) & (kind == 2)).sum())
            o["answers"] += int((kind == 2).sum())
    return dict(name=os.path.basename(path), frames=n, **{k.replace(" ", "_"): v for k, v in out.items()})


def main():
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", type=int, default=16)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--split", default="v2_mixed_test")
    a = ap.parse_args()
    gt = dataset.outlines()
    paths = [p for p in dataset.split(a.split) if os.path.basename(p) in gt]
    paths = paths[::max(1, len(paths) // a.puzzles)][:a.puzzles]
    rows = Parallel(n_jobs=a.jobs)(delayed(run)(p, a.frames) for p in paths)
    n = sum(r["frames"] for r in rows)
    summary = {}
    for k in ("last_solved_reading", "fused_readings"):
        s = {f: sum(r[k][f] for r in rows) for f in rows[0][k]}
        summary[k] = dict(grid_found=s["found"] / n, correct_solution=s["solved"] / n, wrong_solution=s["wrong"] / n,
                          cell_acc=s["digits"] / max(s["cells"], 1), false_alarms=s["false_alarms"] / max(s["answers"], 1))
    if a.split != "v2_mixed_test":
        print(json.dumps(summary, indent=1))
        return
    res = os.path.join(ROOT, "results")
    with open(os.path.join(res, "video.json"), "w") as f:
        json.dump(dict(puzzles=len(rows), frames=n, summary=summary, per_video=rows), f, indent=2)
    with open(os.path.join(res, "video.md"), "w") as f:
        f.write(f"{len(rows)} simulated videos of mixed test puzzles, {n} frames\n\n"
                "| overlay uses | grid found | frames with correct solution | frames with wrong solution | "
                "cell acc. | correct answers flagged wrong |\n|---|---|---|---|---|---|\n")
        for k, s in summary.items():
            f.write(f"| {k.replace('_', ' ')} | {s['grid_found']:.1%} | {s['correct_solution']:.1%} | "
                    f"{s['wrong_solution']:.1%} | {s['cell_acc']:.2%} | {s['false_alarms']:.2%} |\n")
    print(open(os.path.join(res, "video.md")).read())


if __name__ == "__main__":
    main()
