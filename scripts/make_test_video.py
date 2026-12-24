"""Make a synthetic 'hand-held camera' video from a dataset photo (moving perspective, zoom,
rotation, changing light and blur) to test the real-time AR app without a webcam.

  python scripts/make_test_video.py [image] [out.mp4]
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sudoku import dataset  # noqa: E402
from sudoku.imgio import imread  # noqa: E402


def frames(src, n=200):
    """Yield the n simulated 640x480 camera frames of the photo `src`."""
    img = imread(src)
    h0, w0 = img.shape[:2]
    W, H = 640, 480
    page = cv2.copyMakeBorder(img, h0 // 3, h0 // 3, w0 // 3, w0 // 3, cv2.BORDER_REPLICATE)
    # centre the virtual camera on the grid (ground-truth outline if known, else image centre)
    q = dataset.outlines().get(os.path.basename(src))
    if q is None:
        q = np.float32([[w0 * 0.2, h0 * 0.2], [w0 * 0.8, h0 * 0.8]])
    gc = q.mean(0) + [w0 // 3, h0 // 3]
    gsize = float(np.ptp(q[:, 1]))
    f = 900.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    for i in range(n):
        t = i / n * 2 * np.pi
        ax, ay, az = 0.35 * np.sin(t), 0.3 * np.sin(2 * t + 1), 0.25 * np.sin(t + 0.5)
        Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
        Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
        Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
        zoom = (0.62 + 0.12 * np.sin(1.5 * t)) * H / gsize
        S = np.array([[zoom, 0, 0], [0, zoom, 0], [0, 0, 1]])
        C = np.array([[1, 0, -gc[0] + 25 * np.sin(2 * t)], [0, 1, -gc[1]], [0, 0, 1]])
        R = Rx @ Ry @ Rz
        # the page plane z = 0 (centred on the grid) seen by a camera at distance f:
        # x_img ~ K [r1 r2 t] [X Y 1]^T  -> the grid centre stays in the middle of the frame
        P = K @ np.column_stack([R[:, 0], R[:, 1], [0, 0, f]])
        Hm = P @ S @ C
        fr = cv2.warpPerspective(page, Hm, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=(60, 50, 40))
        light = 0.75 + 0.25 * np.sin(3 * t)
        xx = np.linspace(0, 1, W)[None, :, None]
        fr = np.clip(fr * (light - 0.3 * xx * (np.sin(t) > 0)), 0, 255).astype(np.uint8)
        if 0.3 * n < i < 0.4 * n:
            fr = cv2.GaussianBlur(fr, (0, 0), 1.5)
        yield fr


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(dataset.ROOT, "mixed", "image1005.jpg")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results", "test_video.mp4")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
    for fr in frames(src):
        vw.write(fr)
    vw.release()
    print("written", out)


if __name__ == "__main__":
    main()
