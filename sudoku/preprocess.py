"""Image preprocessing: illumination correction, thresholding and morphological cleaning.

All binary outputs use the convention ink = 255, paper = 0.
"""
import cv2
import numpy as np


def to_gray(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def resize_max(img, max_side=1000):
    """Downscale so that the longest side is at most max_side. Returns (image, scale)."""
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return img, 1.0
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA), s


def _odd(n):
    n = int(n)
    return n if n % 2 == 1 else n + 1


# ---------------------------------------------------------------- illumination
def illumination_correction(gray, method="divide", ksize=None):
    """Remove uneven lighting / shadows.

    divide : background = morphological closing (removes dark ink), result = gray / background
             (flat-field correction; the dark strokes are kept, the shading gradient is removed)
    tophat : black-hat transform (closing - image) then inverted; same background model but subtractive
    clahe  : contrast limited adaptive histogram equalization (local histogram method)
    none   : unchanged
    """
    if method == "none":
        return gray
    h, w = gray.shape
    if ksize is None:
        ksize = _odd(max(15, min(h, w) // 25))
    if method == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    # closing with a disk larger than the stroke width removes the dark ink and leaves the
    # paper background; it is done on a downscaled copy (much faster, background is smooth anyway)
    small, s = resize_max(gray, 400)
    k_small = _odd(max(5, ksize * s))
    se_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, se_small)
    bg = cv2.GaussianBlur(bg, (0, 0), k_small / 3)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    if method == "divide":
        out = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)
        out = np.clip(out * 255.0, 0, 255)
        return out.astype(np.uint8)
    if method == "tophat":
        blackhat = cv2.subtract(bg, gray)  # ink becomes bright
        return cv2.bitwise_not(cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX))
    raise ValueError(method)


# ---------------------------------------------------------------- thresholding
def sauvola(gray, window=25, k=0.2, R=128.0):
    """Sauvola & Pietikainen (2000): T = m * (1 + k * (s / R - 1)), computed with box filters."""
    g = gray.astype(np.float64)
    mean = cv2.boxFilter(g, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    sqmean = cv2.boxFilter(g * g, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(sqmean - mean * mean, 0))
    T = mean * (1 + k * (std / R - 1))
    return np.where(g < T, 255, 0).astype(np.uint8)


def threshold(gray, method="adaptive_mean", block=None, C=7):
    """Binarize (ink = 255). block defaults to ~1/30 of the shorter side."""
    h, w = gray.shape
    if block is None:
        block = _odd(max(11, min(h, w) // 30))
    if method == "otsu":
        g = cv2.GaussianBlur(gray, (5, 5), 0)
        _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return b
    if method == "adaptive_mean":
        g = cv2.GaussianBlur(gray, (5, 5), 0)
        return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, C)
    if method == "adaptive_gaussian":
        g = cv2.GaussianBlur(gray, (5, 5), 0)
        return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, C)
    if method == "sauvola":
        # camera images have thick strokes and little texture: a window of two blocks and a
        # small k work much better than the k = 0.2 suggested for scanned pages
        # (grid detection on a 67-image subset: k=0.2 -> 38/67, k=0.05 & 2x window -> 67/67)
        g = cv2.GaussianBlur(gray, (3, 3), 0)
        return sauvola(g, window=_odd(2 * block), k=0.05)
    raise ValueError(method)


# ---------------------------------------------------------------- morphology
def remove_small_components(binary, min_area):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= min_area).astype(np.uint8) * 255
    return keep[lab]


def morph_clean(binary, min_area=None):
    """Opening removes salt noise, closing bridges 1-px gaps in grid lines,
    then tiny connected components are discarded."""
    h, w = binary.shape
    se3 = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    b = cv2.morphologyEx(binary, cv2.MORPH_OPEN, se3)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, se3)
    if min_area is None:
        min_area = max(8, (h * w) // 40000)
    return remove_small_components(b, min_area)


def preprocess(img, illum="tophat", thresh="adaptive_mean", clean=True):
    """Full preprocessing chain. Returns (corrected gray, binary)."""
    gray = to_gray(img)
    corr = illumination_correction(gray, illum)
    b = threshold(corr, thresh)
    if clean:
        b = morph_clean(b)
    return corr, b
