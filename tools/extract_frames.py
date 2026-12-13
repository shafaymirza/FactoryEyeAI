"""Sample still frames from the training-only footage for pseudo-labelling.

Clips used in the demo and in the counting evaluation are listed in
configs/clips.yaml under `demo` and are never sampled here.
"""
import argparse
import glob
import os

import cv2
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", default=["data/footage/raw", "data/footage/yt480", "data/footage/yt480b"])
    ap.add_argument("--out", default="data/frames")
    ap.add_argument("--every", type=float, default=2.0, help="seconds between samples")
    ap.add_argument("--max-per-clip", type=int, default=40)
    a = ap.parse_args()
    held_out = set(yaml.safe_load(open("configs/clips.yaml"))["demo"])
    os.makedirs(a.out, exist_ok=True)
    total = 0
    for d in a.src:
        for f in sorted(glob.glob(os.path.join(d, "*.mp4"))):
            name = os.path.splitext(os.path.basename(f))[0]
            if name in held_out:
                continue
            c = cv2.VideoCapture(f)
            fps = c.get(cv2.CAP_PROP_FPS) or 25
            n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(1, int(fps * a.every))
            idx = list(range(step // 2, n, step))
            if len(idx) > a.max_per_clip:
                idx = idx[:: len(idx) // a.max_per_clip + 1]
            for i in idx:
                c.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, im = c.read()
                if not ok:
                    continue
                h, w = im.shape[:2]
                if max(h, w) > 1280:
                    s = 1280 / max(h, w)
                    im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(a.out, f"{name}_{i:06d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
                total += 1
    print("frames:", total)


if __name__ == "__main__":
    main()
