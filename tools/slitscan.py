"""Hand-count helper. Samples the pixels under the counting line in every frame and stacks them
side by side, so each bottle that crosses the line leaves one stripe. Tick marks every 25 frames
help read off the frame where each bottle crosses. The counts in configs/ground_truth.yaml were
made from these images and checked against the frames themselves.

    python tools/slitscan.py VIDEO --clip NAME [--px 3] [--out assets/slitscan_NAME.png]
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from factoryeye.config import Settings  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--clip")
    ap.add_argument("--config", default="configs/lines.yaml")
    ap.add_argument("--px", type=int, default=3, help="output pixels per frame")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--out")
    a = ap.parse_args()
    clip = a.clip or os.path.splitext(os.path.basename(a.video))[0]
    s = Settings.load(a.config, clip)
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(3)), int(cap.get(4))
    x1, y1, x2, y2 = s.line[0] * W, s.line[1] * H, s.line[2] * W, s.line[3] * H
    n = int(np.hypot(x2 - x1, y2 - y1))
    xs = np.linspace(x1, x2, n).astype(np.float32)
    ys = np.linspace(y1, y2, n).astype(np.float32)
    cols, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok or (a.end is not None and i >= a.end):
            break
        if i >= a.start:
            col = cv2.remap(f, xs[:, None], ys[:, None], cv2.INTER_LINEAR)
            cols.append(np.repeat(col, a.px, axis=1))
        i += 1
    img = np.hstack(cols)
    img = cv2.resize(img, (img.shape[1], min(img.shape[0], 360)))
    bar = np.full((28, img.shape[1], 3), 255, np.uint8)
    for k in range(0, len(cols), 5):
        x = k * a.px
        big = (k + a.start) % 25 == 0
        cv2.line(bar, (x, 0), (x, 12 if big else 5), (0, 0, 0), 1)
        if big:
            cv2.putText(bar, str(k + a.start), (x + 2, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    out = a.out or f"slitscan_{clip}.png"
    cv2.imwrite(out, np.vstack([img, bar]))
    print(out, len(cols), "frames")


if __name__ == "__main__":
    main()
