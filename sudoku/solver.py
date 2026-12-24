"""Backtracking Sudoku solver (bitmasks + minimum-remaining-values heuristic) and helpers."""
import numpy as np

ALL = 0x3FE  # bits 1..9
CORRECT, WRONG, UNVERIFIED = 1, -1, 2   # values of check_answers (0 = no answer in the cell)


def conflicts(grid):
    """Return the set of (r, c) cells whose digit is repeated in a row, column or box."""
    g = np.asarray(grid)
    bad = set()
    for r in range(9):
        for c in range(9):
            v = g[r, c]
            if v == 0:
                continue
            br, bc = 3 * (r // 3), 3 * (c // 3)
            peers = [(r, j) for j in range(9) if j != c] + [(i, c) for i in range(9) if i != r] + \
                    [(i, j) for i in range(br, br + 3) for j in range(bc, bc + 3) if (i, j) != (r, c)]
            if any(g[i, j] == v for i, j in peers):
                bad.add((r, c))
    return bad


def solve(grid, max_nodes=200000, count_solutions=False):
    """Solve a 9x9 grid (0 = empty). Returns the solved array or None.
    With count_solutions=True returns (first_solution, number_of_solutions up to 2); the number is
    -1 when the node budget ran out before the search could tell (so it never claims uniqueness)."""
    g = np.array(grid, dtype=int).reshape(9, 9)
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
    empty = []
    for r in range(9):
        for c in range(9):
            v = int(g[r, c])
            if v:
                b = 1 << v
                bi = 3 * (r // 3) + c // 3
                if rows[r] & b or cols[c] & b or boxes[bi] & b:
                    return (None, 0) if count_solutions else None
                rows[r] |= b; cols[c] |= b; boxes[bi] |= b
            else:
                empty.append((r, c))
    sols = []
    nodes = [0]
    exhausted = [False]

    def rec():
        if nodes[0] > max_nodes:
            exhausted[0] = True
            return True
        if not empty:
            sols.append(g.copy())
            return len(sols) >= (2 if count_solutions else 1)
        # MRV: the empty cell with the fewest candidates
        best_i, best_m, best_n = -1, 0, 10
        for i, (r, c) in enumerate(empty):
            m = ALL & ~(rows[r] | cols[c] | boxes[3 * (r // 3) + c // 3])
            n = m.bit_count()
            if n < best_n:
                best_i, best_m, best_n = i, m, n
                if n <= 1:
                    break
        if best_n == 0:
            return False
        r, c = empty.pop(best_i)
        bi = 3 * (r // 3) + c // 3
        m = best_m
        while m:
            b = m & -m
            m ^= b
            nodes[0] += 1
            g[r, c] = b.bit_length() - 1
            rows[r] |= b; cols[c] |= b; boxes[bi] |= b
            if rec():
                return True
            rows[r] ^= b; cols[c] ^= b; boxes[bi] ^= b
        g[r, c] = 0
        empty.insert(best_i, (r, c))
        return False

    rec()
    if count_solutions:
        n = -1 if exhausted[0] and len(sols) < 2 else len(sols)
        return (sols[0] if sols else None), n
    return sols[0] if sols else None


def solve_with_correction(digits, probs, max_fix=2):
    """Solve a recognised grid. If the givens conflict or have no solution, the least confident
    digits are replaced by their next best classes (recognition-error correction).
    digits: 9x9 ints (0 = empty); probs: 9x9x9 class probabilities for digits 1..9 (or None).
    Returns (solution or None, corrected givens)."""
    g = np.array(digits, int)
    sol = solve(g)
    if sol is not None or probs is None:
        return sol, g
    filled = [(r, c) for r in range(9) for c in range(9) if g[r, c]]
    bad = conflicts(g)
    # candidates to fix: conflicting cells first, then the least confident ones
    conf = {rc: probs[rc][g[rc] - 1] for rc in filled}
    order = sorted(filled, key=lambda rc: (rc not in bad, conf[rc]))[:8]
    alts = []
    for rc in order:
        p = probs[rc].copy()
        p[g[rc] - 1] = -1
        for d in np.argsort(-p)[:2]:
            alts.append((conf[rc] - p[d], rc, d + 1))
        alts.append((conf[rc], rc, 0))   # or treat the cell as empty (noise)
    alts.sort()
    for _, rc, d in alts[:12]:
        h = g.copy(); h[rc] = d
        sol = solve(h)
        if sol is not None:
            return sol, h
    if max_fix >= 2:
        for i in range(min(6, len(alts))):
            for j in range(i + 1, min(10, len(alts))):
                (_, rc1, d1), (_, rc2, d2) = alts[i], alts[j]
                if rc1 == rc2:
                    continue
                h = g.copy(); h[rc1] = d1; h[rc2] = d2
                sol = solve(h, max_nodes=50000)
                if sol is not None:
                    return sol, h
    return None, g


def reconcile(givens, answers, solution, probs, hand, min_gain=3, max_suspects=10):
    """Use the handwritten answers as evidence against a wrong given. One wrong given (a misread
    digit, or an answer taken for print) can leave exactly one, wrong, solution, which then
    contradicts many answers at once. Each doubtful given is therefore tentatively turned into an
    answer or replaced by its second most probable digit; the change is accepted only if the
    solution stays unique and agrees with at least `min_gain` more answers.
    Returns (solution, givens, answers), unchanged if there is no better explanation."""
    def agree(sol, ans):
        return int(((ans > 0) & (ans == sol)).sum())
    base = agree(solution, answers)
    best = (base + min_gain - 1, solution, givens, answers)
    if (answers > 0).sum() - base < min_gain:
        return best[1:]
    cells = [rc for rc in zip(*np.nonzero(givens)) if probs[rc].any()]
    doubt = {rc: max(float(hand[rc]), 1 - float(probs[rc][givens[rc] - 1])) for rc in cells}
    for rc in sorted(cells, key=lambda x: -doubt[x])[:max_suspects]:
        p = probs[rc].copy()
        p[givens[rc] - 1] = -1
        for d in (0, int(p.argmax()) + 1):
            g, a = givens.copy(), answers.copy()
            g[rc] = d
            if d == 0:
                a[rc] = givens[rc]
            sol, n = solve(g, max_nodes=5000, count_solutions=True)
            # the moved digit itself does not count as support
            if n == 1 and agree(sol, answers) > best[0]:
                best = (agree(sol, answers), sol, g, a)
    return best[1:]


def check_answers(printed, handwritten, solution, probs=None, tau=0.0, unique=True):
    """Compare the user's handwritten digits with the solution.
    Returns 9x9 array: 0 = no answer, CORRECT (1), WRONG (-1) or UNVERIFIED (2).
    Without a unique solution an answer can only be refuted, never confirmed: it is WRONG if it
    breaks the row/column/box rule or makes the givens unsolvable, otherwise UNVERIFIED.
    With probs (9x9x9) and tau > 0 an answer is flagged wrong only if the recogniser gives the
    correct digit a probability below tau, i.e. a hard-to-read answer that could well be the
    correct digit is not reported as a mistake (fewer false alarms, a few more missed errors)."""
    out = np.zeros((9, 9), int)
    hw = np.asarray(handwritten)
    if solution is None or not unique:
        bad = conflicts(np.where(hw > 0, hw, printed))
        for r, c in zip(*np.nonzero(hw)):
            wrong = (r, c) in bad
            if not wrong and solution is not None:   # several solutions: does any contain it?
                g = np.array(printed, int)
                g[r, c] = hw[r, c]
                wrong = solve(g, max_nodes=5000, count_solutions=True)[1] == 0
            out[r, c] = WRONG if wrong else UNVERIFIED
        return out
    m = hw > 0
    out[m] = np.where(hw[m] == solution[m], 1, -1)
    if probs is not None and tau > 0:
        for r, c in zip(*np.nonzero(out == -1)):
            if probs[r, c, solution[r, c] - 1] >= tau:
                out[r, c] = 1
    return out
