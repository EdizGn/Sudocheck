"""python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sudoku.solver import (CORRECT, UNVERIFIED, WRONG, check_answers, conflicts, reconcile, solve,  # noqa: E402
                           solve_with_correction)

PUZZLE = np.array([[int(c) for c in r] for r in (
    "530070000", "600195000", "098000060", "800060003", "400803001",
    "700020006", "060000280", "000419005", "000080079")])
SOLUTION = np.array([[int(c) for c in r] for r in (
    "534678912", "672195348", "198342567", "859761423", "426853791",
    "713924856", "961537284", "287419635", "345286179")])


def probs_for(grid, conf=0.99):
    p = np.full((9, 9, 9), (1 - conf) / 8)
    for r, c in zip(*np.nonzero(grid)):
        p[r, c, grid[r, c] - 1] = conf
    return p


class SolverTest(unittest.TestCase):
    def test_solves_and_keeps_the_input(self):
        g = PUZZLE.copy()
        np.testing.assert_array_equal(solve(g), SOLUTION)
        np.testing.assert_array_equal(g, PUZZLE)

    def test_conflicting_givens(self):
        g = PUZZLE.copy()
        g[0, 2] = 5                                   # second 5 in the first row
        self.assertIsNone(solve(g))
        self.assertEqual(conflicts(g), {(0, 0), (0, 2)})

    def test_solution_count(self):
        self.assertEqual(solve(PUZZLE, count_solutions=True)[1], 1)
        self.assertEqual(solve(np.zeros((9, 9), int), count_solutions=True)[1], 2)

    def test_exhausted_budget_never_means_unique(self):
        for n in range(1, 200):
            self.assertNotEqual(solve(np.zeros((9, 9), int), max_nodes=n, count_solutions=True)[1], 1)

    def test_misread_given_is_repaired(self):
        g = PUZZLE.copy()
        g[0, 0] = 6                                   # 5 read as 6, conflicts with the column
        p = probs_for(g)
        p[0, 0] = 0.01
        p[0, 0, 5], p[0, 0, 4] = 0.5, 0.4
        sol, fixed = solve_with_correction(g, p)
        np.testing.assert_array_equal(sol, SOLUTION)
        self.assertEqual(fixed[0, 0], 5)


class ReconcileTest(unittest.TestCase):
    """A puzzle whose givens stay uniquely solvable after one of them is changed."""

    def setUp(self):
        for r, c in zip(*np.nonzero(PUZZLE)):
            for d in range(1, 10):
                g = PUZZLE.copy()
                g[r, c] = d
                sol, n = solve(g, count_solutions=True)
                if d != PUZZLE[r, c] and n == 1:
                    self.cell, self.bad, self.bad_sol = (r, c), g, sol
                    return
        self.skipTest("no such change")

    def test_answers_expose_a_wrong_given(self):
        answers = np.where(PUZZLE == 0, SOLUTION, 0)
        p = probs_for(self.bad, 0.6)
        p[self.cell][PUZZLE[self.cell] - 1] = 0.35
        sol, givens, _ = reconcile(self.bad, answers, self.bad_sol, p, np.zeros((9, 9)))
        np.testing.assert_array_equal(sol, SOLUTION)
        np.testing.assert_array_equal(givens, PUZZLE)

    def test_real_mistakes_do_not_change_correct_givens(self):
        answers = np.where(PUZZLE == 0, SOLUTION, 0)
        for r, c in list(zip(*np.nonzero(answers)))[::6]:
            answers[r, c] = answers[r, c] % 9 + 1      # nine wrong answers
        sol, givens, _ = reconcile(PUZZLE, answers, SOLUTION, probs_for(PUZZLE), np.zeros((9, 9)))
        np.testing.assert_array_equal(sol, SOLUTION)
        np.testing.assert_array_equal(givens, PUZZLE)


class CheckTest(unittest.TestCase):
    def test_correct_and_wrong(self):
        hw = np.zeros((9, 9), int)
        hw[0, 2], hw[0, 3] = 4, 1                     # solution: 4 and 6
        out = check_answers(PUZZLE, hw, SOLUTION)
        self.assertEqual((out[0, 2], out[0, 3]), (CORRECT, WRONG))
        self.assertEqual(np.count_nonzero(out), 2)

    def test_unreadable_answer_is_not_reported(self):
        hw = np.zeros((9, 9), int)
        hw[0, 3] = 1
        p = probs_for(hw)
        p[0, 3, 5] = 0.05                             # could well be the correct 6
        self.assertEqual(check_answers(PUZZLE, hw, SOLUTION, p, tau=0.02)[0, 3], CORRECT)

    def test_no_solution_is_never_shown_as_correct(self):
        hw = np.zeros((9, 9), int)
        hw[0, 2], hw[0, 3] = 4, 5                     # the 5 repeats a given of the row
        out = check_answers(PUZZLE, hw, None)
        self.assertEqual((out[0, 2], out[0, 3]), (UNVERIFIED, WRONG))

    def test_ambiguous_puzzle_does_not_reject_a_valid_answer(self):
        out = check_answers(np.zeros((9, 9), int), SOLUTION, solve(np.zeros((9, 9), int)), unique=False)
        self.assertTrue((out == UNVERIFIED).all())


if __name__ == "__main__":
    unittest.main()
