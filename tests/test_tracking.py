"""Frame fusion and tracking, with a scripted reader instead of images."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_solver import PUZZLE, SOLUTION, probs_for  # noqa: E402

from sudoku.pipeline import Result, SudokuReader  # noqa: E402
from sudoku.tracking import LiveTracker, ReadingFusion, align_points  # noqa: E402

POINTS = np.stack(np.meshgrid(np.arange(10.0), np.arange(10.0)), 2) * 50 + 100
OTHER = (10 - PUZZLE) * (PUZZLE > 0)                  # another valid puzzle, same pattern


class ScriptedReader(SudokuReader):
    """A "frame" is a digit grid (0 = empty) or None when the grid is not found."""

    def __init__(self):                               # no models needed
        self.tau, self.reads = 0.02, 0

    def read(self, frame, corners=None, rotation=None, solve=True):
        self.reads += 1
        res = self.locate(frame)
        if res.found:
            self.classify(res, frame > 0, probs_for(frame), np.zeros((9, 9)))
            if solve:
                self.decide(res)
        return res

    def locate(self, frame, rotation=0):
        if frame is None:
            return Result()
        return Result(found=True, points=POINTS.copy(), rotation=rotation)


class FusionTest(unittest.TestCase):
    def setUp(self):
        self.reader = ScriptedReader()

    def test_one_misread_digit_is_outvoted(self):
        fusion = ReadingFusion(self.reader)
        for _ in range(3):
            fusion.add(self.reader.read(PUZZLE))
        bad = PUZZLE.copy()
        bad[4, 4 - 1] = 0
        bad[8, 8] = 3
        fusion.add(self.reader.read(bad))
        np.testing.assert_array_equal(fusion.fused.digits, PUZZLE)
        np.testing.assert_array_equal(fusion.fused.solution, SOLUTION)

    def test_outlier_is_ignored_but_a_new_puzzle_is_adopted(self):
        fusion = ReadingFusion(self.reader, patience=3)
        fusion.add(self.reader.read(PUZZLE))
        self.assertFalse(fusion.add(self.reader.read(OTHER)))
        np.testing.assert_array_equal(fusion.fused.digits, PUZZLE)
        fusion.add(self.reader.read(OTHER))
        self.assertTrue(fusion.add(self.reader.read(OTHER)))
        np.testing.assert_array_equal(fusion.fused.digits, OTHER)


class TrackerTest(unittest.TestCase):
    def test_reads_only_every_fifth_frame(self):
        reader = ScriptedReader()
        tracker = LiveTracker(reader, read_every=5)
        for _ in range(11):
            res = tracker.process(PUZZLE)
            np.testing.assert_array_equal(res.solution, SOLUTION)
        self.assertEqual(reader.reads, 3)             # frames 0, 5 and 10

    def test_forgets_after_a_long_loss(self):
        tracker = LiveTracker(ScriptedReader(), keep=3)
        tracker.process(PUZZLE)
        for _ in range(3):
            self.assertFalse(tracker.process(None).found)
        self.assertIsNotNone(tracker.fusion.fused)
        tracker.process(None)
        self.assertIsNone(tracker.fusion.fused)

    def test_overlay_does_not_jump_when_the_corner_order_changes(self):
        for k in range(4):
            moved = np.rot90(POINTS + 3, k, axes=(0, 1))
            np.testing.assert_allclose(align_points(moved, POINTS), POINTS + 3)


if __name__ == "__main__":
    unittest.main()
