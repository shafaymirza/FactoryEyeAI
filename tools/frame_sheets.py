"""Hand-count helper: tiles a crop around the counting line from every frame, with the frame number,
so bottles can be followed across the line frame by frame.

    python tools/frame_sheets.py VIDEO --clip NAME --box x1,y1,x2,y2 [--per 96] [--outdir DIR]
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
    ap.add_argument("--box", required=True, help="crop x1,y1,x2,y2 as fractions of the frame")
    ap.add_argument("--tile", type=int, default=110, help="tile width in pixels")
    ap.add_argument("--cols", type=int, default=12)
    ap.add_argument("--per", type=int, default=96)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    clip = a.clip or os.path.splitext(os.path.basename(a.video))[0]
    s = Settings.load(a.config, clip)
    cap = cv2.VideoCapture(a.video)
    W, H = cap.get(3), cap.get(4)
    bx = [float(v) for v in a.box.split(",")]
    X1, Y1, X2, Y2 = int(bx[0] * W), int(bx[1] * H), int(bx[2] * W), int(bx[3] * H)
    lx1, ly1, lx2, ly2 = s.line[0] * W - X1, s.line[1] * H - Y1, s.line[2] * W - X1, s.line[3] * H - Y1
    sc = a.tile / (X2 - X1)
    th = int((Y2 - Y1) * sc)
    tiles, i, sheet = [], 0, 0
    os.makedirs(a.outdir, exist_ok=True)

    def flush():
        nonlocal tiles, sheet
        if not tiles:
            return
        while len(tiles) % a.cols:
            tiles.append(np.zeros_like(tiles[0]))
        g = np.vstack([np.hstack(tiles[k:k + a.cols]) for k in range(0, len(tiles), a.cols)])
        cv2.imwrite(os.path.join(a.outdir, f"{clip}_sheet{sheet:02d}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tiles, sheet = [], sheet + 1

    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % a.step == 0:
            t = cv2.resize(f[Y1:Y2, X1:X2], (a.tile, th), interpolation=cv2.INTER_AREA)
            cv2.line(t, (int(lx1 * sc), int(ly1 * sc)), (int(lx2 * sc), int(ly2 * sc)), (0, 255, 255), 1)
            cv2.rectangle(t, (0, 0), (a.tile - 1, th - 1), (40, 40, 40), 1)
            cv2.putText(t, str(i), (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
            cv2.putText(t, str(i), (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(t)
            if len(tiles) == a.per:
                flush()
        i += 1
    flush()
    print(sheet, "sheets,", i, "frames")


if __name__ == "__main__":
    main()
