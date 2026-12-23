"""From a rectified grid to normalized 28x28 digit images (MNIST-like) plus colour features."""
import cv2
import numpy as np

from .grid import WARP, extract_cells
from .preprocess import illumination_correction, to_gray

NORM = 28


def _binarize_grid(gray_corr):
    """Binarize the rectified, illumination-corrected grid (ink = 255)."""
    g = cv2.GaussianBlur(gray_corr, (3, 3), 0)
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12)


def _digit_mask(cb):
    """Select the digit components inside one binary cell. Returns mask or None (empty cell)."""
    n = cb.shape[0]
    m = int(round(n * 0.08))                         # drop residues of the grid lines
    inner = np.zeros_like(cb)
    inner[m:n - m, m:n - m] = cb[m:n - m, m:n - m]
    k, lab, st, cen = cv2.connectedComponentsWithStats(inner, connectivity=8)
    best, best_area = None, 0
    for i in range(1, k):
        x, y, w, h, a = st[i]
        cx, cy = cen[i]
        if a < n * n * 0.012 or max(w, h) < 0.28 * n:      # max(): also digits lying sideways
            continue
        if not (0.2 * n < cx < 0.8 * n and 0.2 * n < cy < 0.8 * n):
            continue
        if w > 0.85 * n or h > 0.9 * n:              # a grid line left after a bad warp
            continue
        # residues of grid lines touch the cleared margin; a real digit rarely touches it on
        # two sides, or on one side while being a thin straight stroke
        touch = (x <= m) + (y <= m) + (x + w >= n - m) + (y + h >= n - m)
        fill = a / float(w * h)
        if touch >= 2 or (touch == 1 and (min(w, h) < 0.12 * n or fill < 0.25)):
            continue
        if a > best_area:
            best, best_area = i, a
    if best is None:
        return None
    x, y, w, h, _ = st[best]
    # add the other pieces of a broken (handwritten) digit lying in the same column band
    mask = (lab == best)
    for i in range(1, k):
        if i == best:
            continue
        xi, yi, wi, hi, ai = st[i]
        if ai < 6:
            continue
        if xi + wi < x - 0.12 * n or xi > x + w + 0.12 * n:
            continue
        if yi + hi < y - 0.15 * n or yi > y + h + 0.15 * n:
            continue
        mask |= (lab == i)
    return mask.astype(np.uint8) * 255


def normalize_digit(ink, mask):
    """Crop the digit, scale it into a 20x20 box keeping the aspect ratio and centre it in 28x28
    by its centre of mass (as in MNIST)."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    crop = (ink.astype(np.float32) * (m > 0))[y0:y1, x0:x1]
    if crop.max() > 0:
        crop = crop / crop.max()
    h, w = crop.shape
    s = 20.0 / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((NORM, NORM), np.float32)
    oy, ox = (NORM - nh) // 2, (NORM - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = crop
    tot = out.sum()
    if tot > 0:
        yy, xx = np.mgrid[:NORM, :NORM]
        cy, cx = (yy * out).sum() / tot, (xx * out).sum() / tot
        M = np.float32([[1, 0, NORM / 2 - 0.5 - cx], [0, 1, NORM / 2 - 0.5 - cy]])
        out = cv2.warpAffine(out, M, (NORM, NORM))
    return out


def cell_features(rect_bgr, size=WARP, illum="divide"):
    """Process all 81 cells of a rectified (colour) grid.
    Returns digits (81,28,28) float32 in [0,1], present (81,) bool, colour (81,3) float32 and
    the binary grid (for visualisation)."""
    gray = to_gray(rect_bgr)
    corr = illumination_correction(gray, illum, ksize=31)
    binary = _binarize_grid(corr)
    ink = 255 - corr
    hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV) if rect_bgr.ndim == 3 else None
    cb_list = extract_cells(binary, size)
    ink_list = extract_cells(ink, size)
    hsv_list = extract_cells(hsv, size) if hsv is not None else [None] * 81
    digits = np.zeros((81, NORM, NORM), np.float32)
    present = np.zeros(81, bool)
    colour = np.zeros((81, 3), np.float32)
    for i, (cb, ik, hv) in enumerate(zip(cb_list, ink_list, hsv_list)):
        mask = _digit_mask(cb)
        if mask is None:
            continue
        present[i] = True
        digits[i] = normalize_digit(ik, mask)
        if hv is not None:
            px = hv[mask > 0].astype(np.float32)
            # colour cue for printed (black) vs handwritten (often blue / pencil):
            # mean saturation, mean value, and the "blueness" of the stroke
            blue = np.mean((px[:, 0] > 90) & (px[:, 0] < 135) & (px[:, 1] > 50))
            colour[i] = (px[:, 1].mean() / 255.0, px[:, 2].mean() / 255.0, blue)
    return digits, present, colour, binary
