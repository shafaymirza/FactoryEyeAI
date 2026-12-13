"""Command line: `factoryeye run VIDEO` and `factoryeye eval`."""
import argparse
import json
import os
import sys

from .config import Settings


def _line(txt):
    v = [float(x) for x in txt.split(",")]
    if len(v) != 4:
        raise argparse.ArgumentTypeError("line needs x1,y1,x2,y2 (fractions of the frame)")
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(prog="factoryeye", description="Count bottles on a production line and flag rejects.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process a video file or camera index")
    r.add_argument("video")
    r.add_argument("--config", default="configs/lines.yaml", help="per-clip settings (line position etc.)")
    r.add_argument("--clip", help="key in the config; defaults to the video file name")
    r.add_argument("--line", type=_line, help="counting line x1,y1,x2,y2 as fractions of the frame")
    r.add_argument("--direction", type=int, choices=[-1, 0, 1])
    r.add_argument("--stride", type=int, help="run the detector on every n-th frame")
    r.add_argument("--imgsz", type=int)
    r.add_argument("--stop-after", type=float, help="seconds without a bottle before the stop alert")
    r.add_argument("--no-inspect", action="store_true", help="count only, no quality check")
    r.add_argument("--out", default=None, help="output folder (annotated.mp4, events.csv, summary.json)")
    r.add_argument("--show", action="store_true", help="open the live window")
    r.add_argument("--fast", action="store_true", help="with --show, do not wait for real time")
    r.add_argument("--no-video", action="store_true", help="skip writing annotated.mp4")

    d = sub.add_parser("demo", help="play several clips one after another in the same live window")
    d.add_argument("videos", nargs="+")
    d.add_argument("--config", default="configs/lines.yaml")
    d.add_argument("--out", default="runs")
    d.add_argument("--hold", type=float, default=4.0, help="seconds to keep each final dashboard on screen")

    e = sub.add_parser("eval", help="compare counts with the hand counts in configs/ground_truth.yaml")
    e.add_argument("--runs", default="runs")
    e.add_argument("--truth", default="configs/ground_truth.yaml")

    a = ap.parse_args(argv)
    if a.cmd == "run":
        from .pipeline import run
        clip = a.clip or os.path.splitext(os.path.basename(a.video))[0]
        cfg = a.config if os.path.exists(a.config) else None
        s = Settings.load(cfg, clip, line=a.line, direction=a.direction, stride=a.stride, imgsz=a.imgsz,
                          stop_after=a.stop_after)
        if a.no_inspect:
            s.inspect = False
        out = a.out or os.path.join("runs", clip)
        summ = run(a.video, s, out_dir=out, show=a.show, realtime=not a.fast, save_video=not a.no_video)
        print(json.dumps(summ, indent=2))
        return 0
    if a.cmd == "demo":
        import cv2
        from .pipeline import run
        for k, v in enumerate(a.videos):
            clip = os.path.splitext(os.path.basename(v))[0]
            s = Settings.load(a.config if os.path.exists(a.config) else None, clip)
            summ = run(v, s, out_dir=os.path.join(a.out, clip), show=True, save_video=False,
                       keep_window=k < len(a.videos) - 1, hold=a.hold)
            print(clip, summ["total"], "bottles", flush=True)
        cv2.destroyAllWindows()
        return 0
    if a.cmd == "eval":
        from .evaluate import evaluate
        print(evaluate(a.runs, a.truth))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
