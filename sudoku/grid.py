"""Grid detection (contour-based and Hough-based), perspective correction, dewarping and
cell extraction."""

import cv2
import numpy as np

from .preprocess import preprocess, resize_max, threshold, to_gray

WARP = 450          # side of the rectified grid image (9 cells x 50 px)
CELL = WARP // 9


# ---------------------------------------------------------------- geometry helpers
def order_corners(pts):
    """Return corners as TL, TR, BR, BL (clockwise in image coordinates)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                      # clockwise starting somewhere
    start = np.argmin(pts.sum(axis=1))              # top-left = smallest x + y
    return np.roll(pts, -start, axis=0)


def quad_ok(q, img_shape, min_area_frac=0.02):
    q = order_corners(q)
    h, w = img_shape[:2]
    area = cv2.contourArea(q)
    if area < min_area_frac * h * w:
        return False
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    sides = [np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]
    if min(sides) < 1e-3 or max(sides) / min(sides) > 3.0:
        return False
    for i in range(4):  # interior angles between 35 and 145 degrees
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        if abs(cosang) > np.cos(np.deg2rad(35)):
            return False
    return True


def quad_iou(q1, q2):
    q1 = order_corners(q1)
    q2 = order_corners(q2)
    inter, _ = cv2.intersectConvexConvex(q1, q2)
    union = cv2.contourArea(q1) + cv2.contourArea(q2) - inter
    return inter / union if union > 0 else 0.0


def homography(corners, size=WARP):
    src = order_corners(corners)
    dst = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]])
    return cv2.getPerspectiveTransform(src, dst)


def warp(img, corners, size=WARP):
    """Perspective correction: map the grid quadrilateral to a size x size square."""
    H = homography(corners, size)
    return cv2.warpPerspective(img, H, (size, size), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE), H


# ---------------------------------------------------------------- grid quality score
def gridness(warped_bin, size=WARP):
    """How much the rectified binary image looks like a 9x9 grid (0..1).
    Long horizontal / vertical structures are isolated with a morphological opening and the
    ink density at the 10 expected line positions is compared with the density between them."""
    cell = size / 9.0
    L = int(cell * 0.7)
    hor = cv2.morphologyEx(warped_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    ver = cv2.morphologyEx(warped_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    scores = []
    for prof in (hor.mean(axis=1) / 255.0, ver.mean(axis=0) / 255.0):
        on = []
        for k in range(10):
            p = int(round(k * cell))
            lo, hi = max(0, p - 4), min(size, p + 5)
            on.append(prof[lo:hi].max())
        off = []
        for k in range(9):
            p = int(round((k + 0.5) * cell))
            off.append(prof[p - 8:p + 9].mean())
        scores.append(float(np.mean(np.minimum(on, 1.0)) - np.mean(off)))
    return float(np.clip(min(scores), 0, 1))


# ---------------------------------------------------------------- contour method
def _hull_extremes(c):
    """Corners as the extreme points of the convex hull (min/max of x+y and x-y)."""
    hull = cv2.convexHull(c).reshape(-1, 2).astype(np.float32)
    s, d = hull.sum(axis=1), hull[:, 0] - hull[:, 1]
    return np.float32([hull[np.argmin(s)], hull[np.argmax(d)], hull[np.argmax(s)], hull[np.argmin(d)]])


def _quad_from_contour(c):
    peri = cv2.arcLength(c, True)
    for eps in (0.01, 0.02, 0.03, 0.04, 0.05, 0.07):
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return _hull_extremes(c)


def _refine_sides(c, q):
    """Fit a robust line (Huber) to the contour points of each side of the quadrilateral and
    intersect neighbouring lines. Corrects corners that were cut by blur or by touching ink."""
    pts = c.reshape(-1, 2).astype(np.float32)
    q = order_corners(q)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        ab = b - a
        L = np.linalg.norm(ab)
        if L < 1:
            return None
        n = np.array([-ab[1], ab[0]]) / L
        t = (pts - a) @ ab / (L * L)
        dist = np.abs((pts - a) @ n)
        sel = pts[(dist < 0.03 * L) & (t > 0.15) & (t < 0.85)]   # middle part of the side only
        if len(sel) < 2:
            return None
        vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return None
        t = np.linalg.solve(A, p2 - p1)
        out.append(p1 + t[0] * d1)
    return np.float32(out)


def contour_candidates(binary, max_candidates=5):
    """Largest external contours, each approximated by a quadrilateral in three ways
    (polygon approximation, side line fitting, hull extremes); the grid score picks the best."""
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:max_candidates]
    out = []
    for c in cnts:
        q = _quad_from_contour(c)
        for cand in (q, _refine_sides(c, q), _hull_extremes(c)):
            if cand is not None and quad_ok(cand, binary.shape):
                out.append(order_corners(cand))
    return out


def select_candidate(scored, min_gridness=0.12, rel=1.0):
    """scored: list of (gridness, quad, ...). Returns the entry with the highest grid score.
    With rel < 1 the largest quad among those scoring >= rel * best is taken instead (a page can
    hold several puzzles); on the dataset rel = 1 worked best (193/199 vs 187/199 for rel = 0.7)."""
    scored = [x for x in scored if x[0] >= min_gridness]
    if not scored:
        return None
    best = max(x[0] for x in scored)
    good = [x for x in scored if x[0] >= rel * best]
    return max(good, key=lambda x: cv2.contourArea(x[1]))


# ---------------------------------------------------------------- Hough method
def _intersect(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([r1, r2]))


def _best_progressions(pos, strength, span_min, k=4):
    """Find sets of 10 almost equally spaced lines (the 10 grid lines).
    Score = strength of the lines found at the expected positions minus a penalty for strong
    lines inside the span that do not fit the progression. Returns the k best (first, last)
    index pairs."""
    n = len(pos)
    pos = np.asarray(pos)
    strength = np.asarray(strength)
    found = []
    for a in range(n):
        for b in range(a + 1, n):
            span = pos[b] - pos[a]
            if span < span_min:
                continue
            d = span / 9.0
            tol = 0.2 * d
            exp = pos[a] + d * np.arange(10)
            dist = np.abs(pos[None, a:b + 1] - exp[:, None])      # 10 x lines-in-span
            nearest = dist.argmin(axis=0)
            fit = dist[nearest, np.arange(dist.shape[1])] <= tol
            matched = np.zeros(10, bool)
            matched[nearest[fit]] = True
            m = matched.sum()
            if m < 7:
                continue
            sw = strength[a:b + 1]
            score = sw[fit].sum() - 0.7 * sw[~fit].sum() - 0.3 * (10 - m)
            found.append((score, a, b))
    found.sort(reverse=True)
    return [(a, b) for _, a, b in found[:k]]


def hough_lines(binary, max_side=700, num_peaks=100):
    """Standard Hough transform (rho = x cos(theta) + y sin(theta)) with non-maximum suppression
    in the accumulator, so that a thick grid line gives a single peak. Returns (N, 2) array of
    (rho, theta, relative votes) in the coordinates of `binary`, strongest first."""
    from skimage.transform import hough_line, hough_line_peaks
    small, s = resize_max(binary, max_side)
    h, w = small.shape
    angles = np.linspace(-np.pi / 2, np.pi / 2, 360, endpoint=False)   # 0.5 degree steps
    acc, ang, dist = hough_line(small > 0, angles)
    pv, pa, pd = hough_line_peaks(acc, ang, dist, min_distance=max(5, int(0.012 * min(h, w))),
                                  min_angle=4, threshold=0.25 * acc.max(), num_peaks=num_peaks)
    if not len(pa):
        return np.zeros((0, 3))
    return np.stack([pd / s, pa, pv / pv.max()], axis=1)


def hough_candidates(binary):
    """Grid detection with the Hough transform:
    lines -> two dominant orientations -> merge duplicates -> pick 10 equally spaced lines per
    orientation -> intersect the outer ones."""
    h, w = binary.shape
    lines = hough_lines(binary)
    if len(lines) < 8:
        return []
    th = lines[:, 1]
    # dominant orientation on the doubled-angle circle (theta and theta+pi are the same line);
    # votes are weighted by rank so that the many weak diagonals through the digits do not win
    wts = 1.0 / (1.0 + np.arange(len(th)) / 5.0)
    hist, edges = np.histogram((2 * th) % (2 * np.pi), bins=90, range=(0, 2 * np.pi), weights=wts)
    hist = hist + np.roll(hist, 1) + np.roll(hist, -1)

    def ang_dist(a, b):
        d = abs(a - b) % np.pi
        return min(d, np.pi - d)

    t1 = (edges[np.argmax(hist)] + np.pi / 90) / 2
    d1 = np.array([ang_dist(t, t1) for t in th])
    g1 = d1 < np.deg2rad(15)
    rest = ~g1 & (d1 > np.deg2rad(60))
    if rest.sum() < 4:
        return []
    th_r = th[rest]
    hist2, _ = np.histogram((2 * th_r) % (2 * np.pi), bins=90, range=(0, 2 * np.pi), weights=wts[rest])
    hist2 = hist2 + np.roll(hist2, 1) + np.roll(hist2, -1)
    t2 = (edges[np.argmax(hist2)] + np.pi / 90) / 2
    g2 = np.array([ang_dist(t, t2) for t in th]) < np.deg2rad(15)

    center = np.array([w / 2.0, h / 2.0])
    groups = []
    for g, tg in ((g1, t1), (g2, t2)):
        ng = np.array([np.cos(tg), np.sin(tg)])
        items = []
        for (r, t, v) in lines[g]:
            n = np.array([np.cos(t), np.sin(t)])
            den = ng @ n
            if abs(den) < 0.3:
                continue
            pos = (r - center @ n) / den       # where the line crosses the centre normal
            items.append((pos, r, t, v))
        if len(items) < 7:
            return []
        items.sort()
        # merge lines closer than tol: keep the strongest (lowest index in vote order)
        tol = max(3.0, 0.008 * min(h, w))
        merged = []
        for it in items:
            if merged and it[0] - merged[-1][-1][0] < tol:
                merged[-1].append(it)
            else:
                merged.append([it])
        reps = []
        for cl in merged:
            top = max(cl, key=lambda c: c[3])
            reps.append((top[0], top[1], top[2], sum(c[3] for c in cl)))
        groups.append(reps)

    sels = []
    for reps in groups:
        pos = [rp[0] for rp in reps]
        pairs = _best_progressions(pos, [rp[3] for rp in reps], span_min=0.12 * min(h, w))
        if not pairs:
            return []
        sels.append([(reps[a][1:3], reps[b][1:3]) for a, b in pairs])
    quads = []
    for o1 in sels[0]:
        for o2 in sels[1]:
            pts = [_intersect(la, lb) for la in o1 for lb in o2]
            if any(p is None for p in pts):
                continue
            q = order_corners(np.array(pts, np.float32))
            if not quad_ok(q, binary.shape):
                continue
            if (q[:, 0] < -0.05 * w).any() or (q[:, 0] > 1.05 * w).any() or \
               (q[:, 1] < -0.05 * h).any() or (q[:, 1] > 1.05 * h).any():
                continue
            wb = cv2.warpPerspective(binary, homography(q), (WARP, WARP), flags=cv2.INTER_NEAREST)
            quads.append((gridness(wb), q))
    quads.sort(key=lambda t: -t[0])
    return [q for _, q in quads[:3]]


# ---------------------------------------------------------------- main detector
def detect_grid(img, method="auto", illum="tophat", thresh="adaptive_mean", max_side=1000,
                min_gridness=0.12, return_debug=False):
    """Detect the Sudoku grid. Returns corners (TL, TR, BR, BL) in original image coordinates
    or None. method: 'contour', 'hough' or 'auto' (both, best grid score wins)."""
    small, s = resize_max(img, max_side)
    corr, binary = preprocess(small, illum=illum, thresh=thresh)
    cands = []
    if method in ("contour", "auto"):
        cands += [("contour", q) for q in contour_candidates(binary)]
    if method in ("hough", "auto"):
        cands += [("hough", q) for q in hough_candidates(binary)]
    scored = []
    for name, q in cands:
        wb = cv2.warpPerspective(binary, homography(q), (WARP, WARP), flags=cv2.INTER_NEAREST)
        scored.append((gridness(wb), q, name))
    best = select_candidate(scored, min_gridness)
    if best is None and scored:
        # a strongly curved page fails the straight-grid score: re-score the best candidates
        # after dewarping (traced curved lines) before giving up
        for g0, q, name in sorted(scored, key=lambda t: -t[0])[:3]:
            pts = dewarp_points(cv2.bitwise_not(binary), q)
            mx, my = grid_maps(pts)
            wb = cv2.remap(binary, mx, my, cv2.INTER_NEAREST)
            g = gridness(wb)
            if g >= min_gridness and (best is None or g > best[0]):
                best = (g, q, name + "+dewarp")
    result = None if best is None else best[1] / s
    if return_debug:
        return result, dict(binary=binary, corrected=corr, scale=s, candidates=cands,
                            best=best)
    return result


# ---------------------------------------------------------------- dewarping
def _follow(mask, y0, cell, xs, band=0.3):
    """Follow one line through the columns xs (in that order), predicting its position from the
    previous samples, so that the search window moves with a curved line."""
    n = mask.shape[0]
    pred, prev, out = y0, None, []
    for x in xs:
        lo, hi = int(max(0, pred - band * cell)), int(min(n, pred + band * cell + 1))
        idx = np.nonzero(mask[lo:hi, x])[0]
        if len(idx):
            y = lo + idx.mean()
            out.append((x, y))
            slope = 0.0 if prev is None else (y - prev[1]) / max(1, x - prev[0])
            prev = (x, y)
            pred = y + slope * (xs[1] - xs[0]) if len(xs) > 1 else y
    return out


def _trace_lines(mask, axis, cell, step=5):
    """Trace each of the 10 lines along one axis and fit a cubic.
    axis=0: horizontal lines y(x); axis=1: vertical lines x(y). The line is followed from both
    ends (where it is anchored by the detected corners) towards the middle. Lines that cannot be
    traced reliably stay straight. Returns 10 poly1d."""
    size = mask.shape[0]
    if axis == 1:
        mask = mask.T
    polys = []
    xs_all = np.arange(2, size - 2, step)
    for k in range(10):
        y0 = min(k * cell, size - 1)
        pts = _follow(mask, y0, cell, xs_all) + _follow(mask, y0, cell, xs_all[::-1])
        if len(pts) < 0.5 * len(xs_all):
            polys.append(np.poly1d([y0]))
            continue
        xs, ys = np.array(pts, float).T
        span = xs.max() - xs.min()
        deg = 3 if span > 0.6 * size else 1
        p = np.poly1d(np.polyfit(xs, ys, deg))
        res = np.abs(p(xs) - ys)
        ok = res < max(2.0, 2.5 * np.median(res))
        if ok.sum() > 10:
            p = np.poly1d(np.polyfit(xs[ok], ys[ok], deg))
        dev = np.abs(p(np.linspace(0, size - 1, 50)) - y0).max()
        polys.append(p if dev < 1.2 * cell else np.poly1d([y0]))
    return polys


def _odd_int(v):
    v = int(v)
    return v if v % 2 else v + 1


def dewarp_points(img, corners, size=WARP):
    """Curved-page dewarping. After the perspective warp, every grid line is traced and fitted
    with a cubic curve; their 10x10 intersections give the true (curved) grid. Returns the 10x10x2
    intersection array in ORIGINAL image coordinates."""
    gray = to_gray(img)
    wg, H = warp(gray, corners, size)
    cell = size / 9.0
    b = threshold(wg, "adaptive_gaussian", block=_odd_int(cell * 0.6), C=5)  # local, per line
    L = int(cell * 0.45)
    hor = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    ver = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    fy = _trace_lines(hor, 0, cell)   # y = fy[r](x)
    fx = _trace_lines(ver, 1, cell)   # x = fx[c](y)
    P = np.zeros((10, 10, 2), np.float32)
    for r in range(10):
        for c in range(10):
            x, y = c * cell, r * cell
            for _ in range(6):
                x = fx[c](y)
                y = fy[r](x)
            if not (np.isfinite(x) and np.isfinite(y)) or abs(x - c * cell) > 1.2 * cell \
                    or abs(y - r * cell) > 1.2 * cell:
                x, y = c * cell, r * cell
            P[r, c] = (x, y)
    Hinv = np.linalg.inv(H)
    return cv2.perspectiveTransform(P.reshape(-1, 1, 2), Hinv).reshape(10, 10, 2)


def grid_maps(points, size=WARP):
    """Build cv2.remap maps that send the curved grid (10x10 points in source coordinates) to a
    regular size x size grid, by bilinear interpolation inside every cell."""
    cell = size / 9.0
    u = np.arange(size, dtype=np.float32)
    c = np.minimum((u / cell).astype(int), 8)
    a = u / cell - c
    C, R = np.meshgrid(c, c)
    A, B = np.meshgrid(a, a)
    P = points
    p00, p01 = P[R, C], P[R, C + 1]
    p10, p11 = P[R + 1, C], P[R + 1, C + 1]
    A, B = A[..., None], B[..., None]
    src = (1 - A) * (1 - B) * p00 + A * (1 - B) * p01 + (1 - A) * B * p10 + A * B * p11
    return src[..., 0].astype(np.float32), src[..., 1].astype(np.float32)


def grid_points(img, corners, dewarp=False, size=WARP):
    """Only the 10x10 grid intersections (no warped image): used for tracking frames."""
    if dewarp:
        return dewarp_points(img, corners, size)
    H = homography(corners, size)
    cell = (size - 1) / 9.0
    reg = np.array([[(c * cell, r * cell) for c in range(10)] for r in range(10)], np.float32)
    return cv2.perspectiveTransform(reg.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(10, 10, 2)


def rectify(img, corners, dewarp=False, size=WARP):
    """Perspective correction (and optionally dewarping). Returns (rectified image, info) where
    info['points'] holds the 10x10 grid intersections in source coordinates."""
    if not dewarp:
        out, H = warp(img, corners, size)
        cell = (size - 1) / 9.0
        reg = np.array([[(c * cell, r * cell) for c in range(10)] for r in range(10)], np.float32)
        pts = cv2.perspectiveTransform(reg.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(10, 10, 2)
        return out, dict(H=H, points=pts)
    pts = dewarp_points(img, corners, size)
    mx, my = grid_maps(pts, size)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, dict(H=homography(corners, size), points=pts)


# ---------------------------------------------------------------- cells
def extract_cells(rectified, size=WARP):
    """Split the rectified grid into 81 cell images (row-major)."""
    cell = size // 9
    return [rectified[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] for r in range(9) for c in range(9)]
