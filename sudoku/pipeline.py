"""End-to-end pipeline: image -> grid -> cells -> digits (printed / handwritten) -> solution ->
answer check -> AR overlay."""
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import grid as G
from . import recognizers as R
from .cells import cell_features
from .preprocess import preprocess
from .solver import CORRECT, WRONG, check_answers, reconcile, solve, solve_with_correction


@dataclass
class Result:
    found: bool = False
    corners: np.ndarray = None
    points: np.ndarray = None         # 10x10x2 grid intersections in image coordinates
    rect: np.ndarray = None           # rectified grid (450x450)
    rotation: int = 0                 # 90-degree turns applied to read the grid upright
    digits: np.ndarray = None         # 9x9 recognised digits (0 = empty)
    kind: np.ndarray = None           # 9x9: 0 empty, 1 printed, 2 handwritten
    probs: np.ndarray = None          # 9x9x9 digit probabilities
    hand: np.ndarray = None           # 9x9 probability of "handwritten"
    givens: np.ndarray = None         # printed digits after error correction
    solution: np.ndarray = None
    unique: bool = False              # the givens allow exactly one solution
    check: np.ndarray = None          # 9x9: 0 no answer, 1 correct, -1 wrong, 2 unverified
    times: dict = field(default_factory=dict)


def _rot_cells(arr, k):
    """Rotate per-cell arrays (81, ...) as if the grid image was rotated by k*90 deg CCW."""
    a = np.rot90(arr.reshape((9, 9) + arr.shape[1:]), k, axes=(0, 1))
    return np.ascontiguousarray(a).reshape(arr.shape)


class SudokuReader:
    def __init__(self, recognizer="cnn", detect_method="auto", dewarp="auto", max_side=1000,
                 try_rotations=True, kind_model="cnn", illum=None):
        self.detect_method, self.dewarp, self.max_side = detect_method, dewarp, max_side
        self.illum = illum
        self.tau = 0.02    # answer check threshold, tuned on training images (solver.check_answers)
        self.try_rotations = try_rotations
        self.cnn = R.load_cnn()
        if recognizer == "cnn":
            self.rec = self.cnn
        elif recognizer == "hog_svm":
            self.rec = R.load_pickle("hog_svm.pkl")
        elif recognizer == "template_train":
            self.rec = R.load_pickle("template_train.pkl")
        elif recognizer == "template_font":
            self.rec = R.TemplateMatcher("font").fit()
        else:
            raise ValueError(recognizer)
        self.kind_model = R.load_pickle("kind_svm.pkl") if kind_model == "svm" else None

    def _det_kw(self):
        """illum=None: the defaults (black-hat for detection, division for the cells);
        otherwise the given method everywhere (used by the robustness test)."""
        return {} if self.illum is None else dict(illum=self.illum)

    def locate(self, img, rotation=0):
        """Fast path for video: find the grid only (no digit reading). The points are returned
        in the orientation `rotation` of a previous full reading."""
        res = Result()
        t0 = time.perf_counter()
        corners = G.detect_grid(img, method=self.detect_method, max_side=self.max_side, **self._det_kw())
        if corners is not None:
            res.found, res.corners, res.rotation = True, corners, rotation
            pts = G.grid_points(img, corners, self.dewarp is True)
            res.points = np.ascontiguousarray(np.rot90(pts, rotation, axes=(0, 1)))
        res.times["total"] = time.perf_counter() - t0
        return res

    # ------------------------------------------------------------ recognition
    def _recognise(self, digits, present, colour):
        """Returns (digit probabilities of the chosen recogniser, CNN probabilities, P(handwritten)).
        The CNN probabilities are always computed: they decide the reading orientation for every
        recogniser (the SVM / template scores are not calibrated enough for that)."""
        idx = np.nonzero(present)[0]
        probs = np.zeros((81, 9), np.float32)
        cnn_p = np.zeros((81, 9), np.float32)
        hand = np.zeros(81, np.float32)
        if len(idx):
            cnn_p[idx], cnn_hand = self.cnn.predict_both(digits[idx], colour[idx])   # one forward pass
            probs[idx] = cnn_p[idx] if self.rec is self.cnn else self.rec.predict_proba(digits[idx])
            if self.kind_model is not None:
                hand[idx] = self.kind_model.predict_proba(digits[idx], colour[idx])
            else:
                hand[idx] = cnn_hand
        return probs, cnn_p, hand

    def read(self, img, corners=None, rotation=None, solve=True):
        """Full reading of one image. `corners` skips the detection; `rotation` (0-3) skips the
        search for the reading orientation when it is already known; solve=False stops after the
        digits (video, where the puzzle is solved from several readings)."""
        res = Result()
        t0 = time.perf_counter()
        if corners is None:
            corners = G.detect_grid(img, method=self.detect_method, max_side=self.max_side,
                                    **self._det_kw())
        res.times["detect"] = time.perf_counter() - t0
        if corners is None:
            return res
        res.found, res.corners = True, corners
        t1 = time.perf_counter()
        if self.dewarp == "auto":
            # dewarp only when the straight rectification does not look like a regular grid
            rect, info = G.rectify(img, corners, dewarp=False)
            g0 = G.gridness(preprocess(rect)[1])
            if g0 < 0.6:
                r1, i1 = G.rectify(img, corners, dewarp=True)
                if G.gridness(preprocess(r1)[1]) > g0:
                    rect, info = r1, i1
        else:
            rect, info = G.rectify(img, corners, dewarp=self.dewarp)
        res.rect, points = rect, info["points"]
        digits, present, colour, _ = cell_features(rect, **({} if self.illum is None else dict(illum=self.illum)))
        res.times["rectify+cells"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        best = None
        turns = [rotation] if rotation is not None else range(4) if self.try_rotations else [0]
        for k in turns:
            d = _rot_cells(digits, k)
            if k:
                d = np.ascontiguousarray(np.rot90(d, k, axes=(1, 2)))
            pr, c = _rot_cells(present, k), _rot_cells(colour, k)
            probs, cnn_p, hand = self._recognise(d, pr, c)
            score = cnn_p[pr].max(1).mean() if pr.any() else 0
            if best is None or score > best[0] + 1e-3:
                best = (score, k, pr, probs, hand)
            if k == 0 and score > 0.97:
                break
        _, k, pr, probs, hand = best
        res.rotation = k
        res.rect = np.ascontiguousarray(np.rot90(rect, k))
        res.points = np.ascontiguousarray(np.rot90(points, k, axes=(0, 1)))
        res.times["recognise"] = time.perf_counter() - t2
        t3 = time.perf_counter()
        self.classify(res, pr.reshape(9, 9), probs.reshape(9, 9, 9), hand.reshape(9, 9))
        if solve:
            self.decide(res)
        res.times["solve"] = time.perf_counter() - t3
        res.times["total"] = time.perf_counter() - t0
        return res

    @staticmethod
    def classify(res, present, probs, hand):
        """Per-cell evidence -> digit and kind of every cell."""
        res.digits = np.where(present, probs.argmax(2) + 1, 0)
        res.kind = np.where(present, np.where(hand > 0.5, 2, 1), 0)
        res.probs, res.hand = probs, hand

    def decide(self, res):
        """Digits and kinds -> givens, solution and answer check (fills `res`). Used for a single
        image and, with the evidence fused over several frames, for video."""
        probs, hand = res.probs, res.hand
        printed = np.where(res.kind == 1, res.digits, 0)
        hand_d = np.where(res.kind == 2, res.digits, 0)
        sol, givens = solve_with_correction(printed, res.probs)
        n_sol = 0
        if sol is not None:
            _, n_sol = solve(givens, count_solutions=True, max_nodes=100000)
        if sol is not None and hand_d.any():
            # a newspaper puzzle has exactly one solution. If the printed digits allow several,
            # some printed digits were probably taken for handwriting: move the handwritten
            # digits that look most "printed" to the givens until the solution is unique.
            order = sorted(zip(*np.nonzero(hand_d)), key=lambda rc: hand[rc])
            g = givens.copy()
            for rc in order[:12]:
                if n_sol == 1:
                    break
                g2 = g.copy()
                g2[rc] = hand_d[rc]
                s2, n2 = solve(g2, count_solutions=True, max_nodes=100000)
                if n2 >= 1:
                    g, sol, n_sol = g2, s2, n2
                    res.kind[rc] = 1
                    hand_d[rc] = 0
            givens = g
        if sol is None and hand_d.any():
            # the printed/handwritten split may be wrong: try with every digit as a given
            sol2, n2 = solve(res.digits, count_solutions=True)
            if sol2 is not None:
                sol, givens, n_sol = sol2, printed, n2
        if n_sol == 1 and hand_d.any():
            sol, givens, moved = reconcile(givens, hand_d, sol, probs, hand)
            res.kind[(moved > 0) & (hand_d == 0)] = 2
            hand_d = moved
        # a printed "digit" that the correction dropped was noise: the cell is really empty, so the
        # overlay must show the solution digit there
        res.kind[(res.kind == 1) & (givens == 0)] = 0
        res.solution, res.givens, res.unique = sol, givens, n_sol == 1
        res.check = check_answers(givens, hand_d, sol, res.probs, tau=self.tau, unique=res.unique)
        return res


# ---------------------------------------------------------------- AR overlay
def _cell_canvas(res, size=G.WARP, show_solution=True, show_check=True):
    cell = size // 9
    canvas = np.zeros((size, size, 3), np.uint8)
    alpha = np.zeros((size, size), np.uint8)
    used = np.zeros((9, 9), bool)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for r in range(9):
        for c in range(9):
            x0, y0 = c * cell, r * cell
            cx, cy = x0 + cell // 2, y0 + cell // 2
            if show_solution and res.solution is not None and res.unique and res.kind[r, c] == 0:
                txt = str(int(res.solution[r, c]))
                (tw, th), _ = cv2.getTextSize(txt, font, 1.2, 3)
                for img, col in ((canvas, (40, 170, 0)), (alpha, 255)):
                    cv2.putText(img, txt, (cx - tw // 2, cy + th // 2), font, 1.2, col, 3, cv2.LINE_AA)
                used[r, c] = True
            if show_check and res.kind[r, c] == 2 and res.check[r, c] != 0:
                # green = correct, red = wrong, amber = cannot be verified (no unique solution)
                col = {CORRECT: (0, 200, 0), WRONG: (0, 0, 255)}.get(int(res.check[r, c]), (0, 190, 255))
                cv2.rectangle(canvas, (x0 + 3, y0 + 3), (x0 + cell - 4, y0 + cell - 4), col, 3)
                cv2.rectangle(alpha, (x0 + 3, y0 + 3), (x0 + cell - 4, y0 + cell - 4), 200, 3)
                if res.check[r, c] == WRONG and res.solution is not None and res.unique:
                    txt = str(int(res.solution[r, c]))
                    for img, cc in ((canvas, (0, 0, 255)), (alpha, 255)):
                        cv2.putText(img, txt, (x0 + cell - 17, y0 + 16), font, 0.5, cc, 2, cv2.LINE_AA)
                used[r, c] = True
    return canvas, alpha, used


def draw_overlay(frame, res, show_solution=True, show_check=True, draw_grid=True):
    """Project the solution / answer check back onto the photo. Every cell is warped with its
    own homography onto the (possibly curved) cell quadrilateral."""
    out = frame.copy()
    if not res.found:
        return out
    P = res.points
    if draw_grid:
        cv2.polylines(out, [np.int32([P[0, 0], P[0, 9], P[9, 9], P[9, 0]])], True, (255, 160, 0), 2, cv2.LINE_AA)
    if res.solution is None and not (res.check is not None and res.check.any()):
        return out
    canvas, alpha, used = _cell_canvas(res, show_solution=show_solution, show_check=show_check)
    cell = G.WARP // 9
    H, W = out.shape[:2]
    for r in range(9):
        for c in range(9):
            if not used[r, c]:
                continue
            dst = np.float32([P[r, c], P[r, c + 1], P[r + 1, c + 1], P[r + 1, c]])
            x0, y0 = np.floor(dst.min(0)).astype(int)
            x1, y1 = np.ceil(dst.max(0)).astype(int) + 1
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            src = np.float32([[c * cell, r * cell], [(c + 1) * cell, r * cell],
                              [(c + 1) * cell, (r + 1) * cell], [c * cell, (r + 1) * cell]])
            M = cv2.getPerspectiveTransform(src, dst - np.float32([x0, y0]))
            pc = cv2.warpPerspective(canvas, M, (x1 - x0, y1 - y0))
            pa = cv2.warpPerspective(alpha, M, (x1 - x0, y1 - y0)).astype(np.float32)[..., None] / 255.0
            roi = out[y0:y1, x0:x1].astype(np.float32)
            out[y0:y1, x0:x1] = (roi * (1 - pa) + pc.astype(np.float32) * pa).astype(np.uint8)
    return out


def render_digits(res, size=450):
    """Schematic picture of what was read: printed digits black, handwritten blue."""
    img = np.full((size, size, 3), 255, np.uint8)
    cell = size // 9
    for i in range(10):
        t = 3 if i % 3 == 0 else 1
        cv2.line(img, (i * cell, 0), (i * cell, size), (0, 0, 0), t)
        cv2.line(img, (0, i * cell), (size, i * cell), (0, 0, 0), t)
    if res.digits is None:
        return img
    for r in range(9):
        for c in range(9):
            d = res.digits[r, c]
            if d:
                col = (0, 0, 0) if res.kind[r, c] == 1 else (200, 80, 0)
                cv2.putText(img, str(int(d)), (c * cell + 15, r * cell + 37), cv2.FONT_HERSHEY_SIMPLEX,
                            1.1, col, 2, cv2.LINE_AA)
    return img
