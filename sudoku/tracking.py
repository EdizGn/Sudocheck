"""Video mode: fuses the digit readings of several frames and keeps the overlay on the moving grid.

A single video frame can be blurred or badly lit, so its reading is only a vote. Every reading adds
its per-cell evidence (is there a digit, class probabilities, P(handwritten)) to an exponentially
decaying average, and the puzzle is solved from the average. The geometry (10x10 grid points)
always comes from the current frame."""
import numpy as np

from .pipeline import Result
from .solver import check_answers


class ReadingFusion:
    """Exponentially weighted average of the per-cell evidence of successive readings.
    decay: weight of the past (0 = use the newest reading only); same: minimum share of equal
    digits for a reading to count as the same puzzle; patience: number of consecutive disagreeing
    readings after which the puzzle is considered replaced (fewer are ignored as bad frames)."""

    def __init__(self, reader, decay=0.8, same=0.7, patience=3):
        self.reader, self.decay, self.same, self.patience = reader, decay, same, patience
        self.reset()

    def reset(self):
        self.fused, self.key, self.strange = None, None, 0
        self.w, self.seen = 0.0, np.zeros((9, 9))
        self.p, self.h = np.zeros((9, 9, 9)), np.zeros((9, 9))

    def agreement(self, res):
        """Share of equal digits among the cells that both the reading and the average see."""
        both = (res.digits > 0) & (self.fused.digits > 0)
        if both.sum() < 10:
            return 0.0
        return float((res.digits == self.fused.digits)[both].mean())

    def add(self, res):
        """Add one full reading. Returns False if it was rejected as an outlier."""
        if self.fused is not None and self.decay > 0 and self.agreement(res) < self.same:
            self.strange += 1
            if self.strange < self.patience:
                return False
            self.reset()
        self.strange = 0
        present = res.digits > 0
        self.w = self.decay * self.w + 1
        self.seen = self.decay * self.seen + present
        self.p = self.decay * self.p + res.probs * present[..., None]
        self.h = self.decay * self.h + res.hand * present
        n = np.maximum(self.seen, 1e-9)
        fused = Result(found=True)
        self.reader.classify(fused, self.seen / self.w > 0.5, self.p / n[..., None], self.h / n)
        key = (fused.digits.tobytes(), fused.kind.tobytes())
        if self.fused is not None and self.fused.unique and key == self.key:
            # same digits as before: keep the solution instead of searching for it again
            old = self.fused
            fused.kind, fused.givens, fused.solution, fused.unique = old.kind, old.givens, old.solution, True
            fused.check = check_answers(old.givens, np.where(old.kind == 2, fused.digits, 0), old.solution,
                                        fused.probs, tau=self.reader.tau)
        else:
            self.reader.decide(fused)
        self.fused, self.key = fused, key
        return True


def best_turn(points, ref):
    """The 90-degree rotation (0-3) of the grid points closest to `ref`, those of the last frame.
    The detector orders corners by image position, so its "top-left" jumps to another corner when
    the page turns past 45 degrees; the overlay must not jump with it."""
    return int(np.argmin([np.linalg.norm(np.rot90(points, k, axes=(0, 1))[::9, ::9] - ref[::9, ::9], axis=2).sum()
                          for k in range(4)]))


def align_points(points, ref):
    return np.ascontiguousarray(np.rot90(points, best_turn(points, ref), axes=(0, 1)))


class LiveTracker:
    """process(frame) -> Result with the current geometry and the fused reading.
    Digits are read every `read_every` frames (every frame until a solution is known); after
    `keep` consecutive frames without a grid everything is forgotten."""

    def __init__(self, reader, read_every=5, keep=20, decay=0.8):
        self.reader, self.read_every, self.keep = reader, read_every, keep
        self.fusion = ReadingFusion(reader, decay=decay)
        self.reset()

    def reset(self):
        self.fusion.reset()
        self.points, self.rotation, self.rect = None, 0, None
        self.since_read, self.lost = 0, 0

    def process(self, frame):
        f = self.fusion.fused
        full = f is None or f.solution is None or self.since_read >= self.read_every - 1
        if full and f is not None and f.unique and self.points is not None:
            # the orientation is known from the last frame: read in this orientation only
            res = self.reader.locate(frame)
            if res.found:
                res = self.reader.read(frame, res.corners, best_turn(res.points, self.points), solve=False)
        elif full:
            res = self.reader.read(frame, solve=False)
        else:
            res = self.reader.locate(frame)
        if not res.found:
            self.lost += 1
            self.since_read += 1
            if self.lost > 2:                 # the page may have turned meanwhile
                self.points = None
            if self.lost > self.keep:
                self.reset()
            return res
        points, accepted = res.points, False
        if full:
            self.since_read = 0
            accepted = self.fusion.add(res)
            if accepted:
                self.rotation, self.rect = res.rotation, res.rect
        else:
            self.since_read += 1
        if not accepted:
            points = align_points(points, self.points) if self.points is not None else \
                np.ascontiguousarray(np.rot90(points, (self.rotation - res.rotation) % 4, axes=(0, 1)))
        self.lost, self.points = 0, points
        out = Result(found=True, corners=res.corners, points=points, rect=self.rect,
                     rotation=self.rotation, times=res.times)
        for name in ("digits", "kind", "probs", "hand", "givens", "solution", "unique", "check"):
            setattr(out, name, getattr(self.fusion.fused, name))
        return out
