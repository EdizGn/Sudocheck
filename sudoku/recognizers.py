"""Digit recognisers compared in the project: template matching, HOG + SVM and a small CNN.
All take normalized 28x28 float images in [0, 1] and predict digits 1..9.
predict_proba returns (N, 9) scores for digits 1..9."""
import os
import pickle

import cv2
import numpy as np

from .cells import NORM, normalize_digit

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
FONT_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
FONTS = ["arial.ttf", "arialbd.ttf", "ARIALN.TTF", "times.ttf", "timesbd.ttf", "verdana.ttf",
         "calibri.ttf", "calibrib.ttf", "georgia.ttf", "tahoma.ttf", "cour.ttf", "consola.ttf",
         "cambriab.ttf", "Candara.ttf", "BOOKOS.TTF", "CENTURY.TTF", "GARA.TTF", "bahnschrift.ttf",
         "segoeui.ttf", "trebuc.ttf", "FRAMDCN.TTF", "constan.ttf", "corbel.ttf", "pala.ttf"]


def _softmax(z, axis=1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


# ================================================================ template matching
def render_font_digits():
    """Render 1..9 with many printed fonts -> (templates (N,28,28), labels)."""
    from PIL import Image, ImageDraw, ImageFont
    T, L = [], []
    for f in FONTS:
        path = os.path.join(FONT_DIR, f)
        if not os.path.exists(path):
            continue
        font = ImageFont.truetype(path, 64)
        for d in range(1, 10):
            im = Image.new("L", (100, 100), 0)
            ImageDraw.Draw(im).text((20, 5), str(d), fill=255, font=font)
            a = np.array(im)
            mask = (a > 100).astype(np.uint8) * 255
            if mask.sum() == 0:
                continue
            T.append(normalize_digit(a, mask))
            L.append(d)
    if not T:  # no TrueType fonts available: OpenCV Hershey fonts
        for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
                     cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_PLAIN):
            for d in range(1, 10):
                a = np.zeros((100, 100), np.uint8)
                cv2.putText(a, str(d), (20, 80), font, 2.5, 255, 5)
                T.append(normalize_digit(a, (a > 100).astype(np.uint8) * 255))
                L.append(d)
    return np.array(T, np.float32), np.array(L)


def _zscore(X):
    X = X.reshape(len(X), -1).astype(np.float32)
    X = X - X.mean(axis=1, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)


class TemplateMatcher:
    """Normalized cross-correlation (= cv2.TM_CCOEFF_NORMED for equal-size images) against a
    bank of templates; the score of a class is its best-matching template.
    source='font' : templates rendered from printed fonts (no training data at all)
    source='train': k-means centroids of the training digits (k per class)"""
    name = "template"

    def __init__(self, source="font", k=10):
        self.source, self.k = source, k
        self.name = f"template_{source}"

    def fit(self, X=None, y=None):
        if self.source == "font":
            T, L = render_font_digits()
        else:
            T, L = [], []
            cv2.setRNGSeed(0)                       # k-means++ starts: reproducible templates
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
            for d in range(1, 10):
                Xd = X[y == d].reshape(-1, NORM * NORM).astype(np.float32)
                k = min(self.k, len(Xd))
                _, _, cent = cv2.kmeans(Xd, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
                T.append(cent.reshape(-1, NORM, NORM))
                L += [d] * k
            T, L = np.concatenate(T), np.array(L)
        self.T, self.L = _zscore(T), L
        return self

    def scores(self, X):
        S = _zscore(X) @ self.T.T          # correlation coefficient with every template
        out = np.full((len(X), 9), -1.0, np.float32)
        for d in range(1, 10):
            out[:, d - 1] = S[:, self.L == d].max(axis=1)
        return out

    def predict_proba(self, X):
        return _softmax(self.scores(X) * 20.0)

    def predict(self, X):
        return self.scores(X).argmax(axis=1) + 1


# ================================================================ HOG + SVM
def hog_features(X):
    """HOG (Dalal & Triggs) on 28x28 digits: 4x4-pixel cells, 2x2-cell blocks, 9 orientations."""
    from skimage.feature import hog
    return np.array([hog(x, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2),
                         block_norm="L2-Hys", feature_vector=True) for x in X], np.float32)


class HogSvm:
    name = "hog_svm"

    def __init__(self, C=10.0):
        self.C = C

    def fit(self, X, y):
        from sklearn.svm import SVC
        self.clf = SVC(C=self.C, kernel="rbf", gamma="scale",
                       decision_function_shape="ovr").fit(hog_features(X), y)
        return self

    def predict_proba(self, X):
        """Pseudo-probabilities: softmax of the one-vs-rest decision values."""
        D = self.clf.decision_function(hog_features(X))
        out = np.zeros((len(X), 9), np.float32)
        out[:, self.clf.classes_ - 1] = _softmax(D * 3.0)
        return out

    def predict(self, X):
        return self.clf.predict(hog_features(X))


class KindSvm:
    """Printed (1) vs handwritten (2) classifier: HOG + stroke colour features, RBF SVM."""
    name = "kind_hog_svm"

    def fit(self, X, colour, kind):
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        F = np.hstack([hog_features(X), colour * 3.0])
        self.sc = StandardScaler().fit(F)
        self.clf = SVC(C=5.0, kernel="rbf", gamma="scale").fit(self.sc.transform(F), kind)
        return self

    def predict_proba(self, X, colour):
        """Probability of 'handwritten'."""
        F = self.sc.transform(np.hstack([hog_features(X), colour * 3.0]))
        d = self.clf.decision_function(F)            # > 0 means classes_[1] (= 2, handwritten)
        return 1.0 / (1.0 + np.exp(-2.0 * d))


# ================================================================ CNN
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_cnn():
    torch, nn = _torch()

    class SmallCNN(nn.Module):
        """LeNet-like CNN with two heads: digit (1..9) and kind (printed / handwritten).
        The kind head also sees the 3 stroke-colour features."""

        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.3))
            self.digit = nn.Linear(128, 9)
            self.kind = nn.Sequential(nn.Linear(128 + 3, 32), nn.ReLU(), nn.Linear(32, 2))

        def forward(self, x, colour):
            h = self.f(x)
            return self.digit(h), self.kind(torch.cat([h, colour], 1))

    return SmallCNN()


def _augment(xb, torch):
    """Random affine (rotation, scale, shift, shear), stroke thickness and blur on a batch."""
    import torch.nn.functional as F
    n = xb.shape[0]
    ang = (torch.rand(n) - 0.5) * 2 * np.deg2rad(12)
    sc = 1 + (torch.rand(n) - 0.5) * 0.25
    sh = (torch.rand(n) - 0.5) * 0.3
    tx, ty = (torch.rand(n) - 0.5) * 0.2, (torch.rand(n) - 0.5) * 0.2
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin + sh, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, xb.shape, align_corners=False)
    xb = F.grid_sample(xb, grid, align_corners=False)
    r = torch.rand(n)
    thick = F.max_pool2d(xb, 3, 1, 1)
    thin = -F.max_pool2d(-xb, 3, 1, 1)
    xb = torch.where((r < 0.2)[:, None, None, None], thick, xb)
    xb = torch.where((r > 0.85)[:, None, None, None], thin, xb)
    blur = F.avg_pool2d(xb, 3, 1, 1)
    xb = torch.where((torch.rand(n) < 0.25)[:, None, None, None], blur, xb)
    xb = xb + 0.05 * torch.randn_like(xb) * (torch.rand(n) < 0.3)[:, None, None, None]
    return xb.clamp(0, 1)


class CNN:
    name = "cnn"

    def __init__(self, epochs=12, seed=0):
        self.epochs, self.seed = epochs, seed
        self.net = None

    def fit(self, X, y, kind=None, colour=None, log=print):
        torch, nn = _torch()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.net = build_cnn()
        Xt = torch.tensor(X[:, None], dtype=torch.float32)
        yt = torch.tensor(y - 1, dtype=torch.long)
        kt = torch.tensor((kind == 2).astype(int) if kind is not None else np.zeros(len(y), int))
        ct = torch.tensor(colour if colour is not None else np.zeros((len(y), 3)), dtype=torch.float32)
        opt = torch.optim.AdamW(self.net.parameters(), 2e-3, weight_decay=1e-4)
        steps = self.epochs * int(np.ceil(len(X) / 128))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
        ce = nn.CrossEntropyLoss()
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(X))
            tot = 0.0
            for i in range(0, len(X), 128):
                idx = perm[i:i + 128]
                xb = _augment(Xt[idx], torch)
                od, ok = self.net(xb, ct[idx])
                loss = ce(od, yt[idx]) + 0.5 * ce(ok, kt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(idx)
            log(f"  epoch {ep + 1}/{self.epochs} loss {tot / len(X):.4f}")
        return self

    def predict_both(self, X, colour=None):
        """(digit probabilities, probability of 'handwritten') from a single forward pass."""
        torch, _ = _torch()
        self.net.eval()
        with torch.no_grad():
            xt = torch.tensor(X[:, None], dtype=torch.float32)
            ct = torch.tensor(colour if colour is not None else np.zeros((len(X), 3)), dtype=torch.float32)
            od, ok = self.net(xt, ct)
            return torch.softmax(od, 1).numpy(), torch.softmax(ok, 1).numpy()[:, 1]

    def predict_proba(self, X, colour=None):
        if len(X) == 0:
            return np.zeros((0, 9), np.float32)
        return self.predict_both(X, colour)[0]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1) + 1

    def kind_proba(self, X, colour):
        """Probability of 'handwritten'."""
        if len(X) == 0:
            return np.zeros(0, np.float32)
        return self.predict_both(X, colour)[1]

    def save(self, path):
        torch, _ = _torch()
        torch.save(self.net.state_dict(), path)

    def load(self, path):
        torch, _ = _torch()
        self.net = build_cnn()
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
        self.net.eval()
        return self


# ================================================================ persistence
def save_pickle(obj, name):
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, name), "wb") as f:
        pickle.dump(obj, f)


def load_pickle(name):
    with open(os.path.join(MODEL_DIR, name), "rb") as f:
        return pickle.load(f)


def load_cnn():
    return CNN().load(os.path.join(MODEL_DIR, "cnn.pt"))
