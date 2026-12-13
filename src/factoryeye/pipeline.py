"""The live loop: detect, track, inspect, count, and draw the dashboard."""
import csv
import json
import os
import time

import cv2

from .counter import LineCounter
from .inspector import Inspector, VoteBook, crop
from .render import Dashboard, compose, draw_video
from .stats import UNCHECKED, Event, LineStats

OUT_W, OUT_H, PANEL_W = 1920, 1080, 640
SHOW_W, SHOW_H = 1440, 810  # live window size (fits a 1080p screen with title bar and taskbar)


def _tracker_path(name):
    here = os.path.join(os.path.dirname(__file__), name)
    return here if os.path.exists(here) else name


def _dpi_aware():
    """Stop Windows from stretching the OpenCV window on scaled displays (keeps text sharp)."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


def run(video, s, out_dir=None, show=False, realtime=True, save_video=True, window="FactoryEye",
        keep_window=False, hold=3.0):
    """Process one video. Returns the summary dict. With show=True it opens a window and plays
    no faster than real time; press q or Esc to stop."""
    from ultralytics import YOLO

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det = YOLO(s.detector)
    insp = Inspector(s.inspector) if s.inspect else None
    a = (s.line[0] * W, s.line[1] * H)
    b = (s.line[2] * W, s.line[3] * H)
    roi = s.roi or [0.0, 0.0, 1.0, 1.0]
    rx1, ry1, rx2, ry2 = int(roi[0] * W), int(roi[1] * H), int(roi[2] * W), int(roi[3] * H)
    counter = LineCounter(a, b, direction=s.direction, min_hits=s.min_hits)
    stats = LineStats(stop_after=s.stop_after)
    votes = VoteBook(reject_conf=s.reject_conf, min_votes=s.min_votes)
    dash = Dashboard(PANEL_W, OUT_H, s.title, s.source, inspect=s.inspect)
    band = 0.22 * max(W, H)  # only inspect bottles close to the counting line

    writer = None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        if save_video:
            writer = cv2.VideoWriter(os.path.join(out_dir, "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (OUT_W, OUT_H))
    if show:
        _dpi_aware()

    boxes, statuses, counted, flash = [], {}, set(), {}
    panel, panel_at, i, t_start = None, -99, 0, time.time()
    proc_times = []
    tracker = _tracker_path(s.tracker)
    loop_t = []
    while True:
        tl = time.time()
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        changed = False
        if i % s.stride == 0:
            t0 = time.time()
            # the detector only looks at the region of interest around the line, at full resolution
            r = det.track(frame[ry1:ry2, rx1:rx2], persist=True, tracker=tracker, imgsz=s.imgsz, conf=s.conf,
                          iou=s.iou, classes=s.classes, verbose=False)[0]
            boxes = []
            if r.boxes is not None and r.boxes.id is not None:
                for tid, (x1, y1, x2, y2) in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist()):
                    boxes.append((tid, x1 + rx1, y1 + ry1, x2 + rx1, y2 + ry1))
            if insp is not None:
                near = []
                for tid, x1, y1, x2, y2 in boxes:
                    c = ((x1 + x2) / 2, (y1 + y2) / 2)
                    # the classifier learned from close-ups: 90% of its training bottles are 223 px or taller
                    if tid not in counted and _dist_to_line(c, a, b) < band and y2 - y1 >= s.min_inspect_px:
                        im = crop(frame, (x1, y1, x2, y2))
                        if im is not None:
                            near.append((tid, im))
                for (tid, _), p in zip(near, insp([im for _, im in near])):
                    votes.add(tid, p)
            for tid, x1, y1, x2, y2 in boxes:
                if counter.update(tid, ((x1 + x2) / 2, (y1 + y2) / 2)):
                    st, conf = votes.decide(tid) if insp is not None else (UNCHECKED, 0.0)
                    stats.add(Event(t, tid, st, conf))
                    statuses[tid] = st
                    counted.add(tid)
                    flash[tid] = i
                    votes.drop(tid)
                    changed = True
            proc_times.append(time.time() - t0)
        stats.tick(t)
        if changed or i - panel_at >= max(1, int(fps / 5)):
            # frames handled per second by the whole loop (read, detect, track, inspect, draw)
            fp = len(loop_t[-30:]) / sum(loop_t[-30:]) if loop_t else None
            panel, panel_at = dash.render(stats, fp, fps), i
        vis = draw_video(frame.copy(), boxes, (*a, *b), statuses, counted,
                         {k for k, v in flash.items() if i - v < fps * 0.4},
                         roi=(rx1, ry1, rx2, ry2) if s.roi else None)
        out = compose(vis, panel, OUT_W, OUT_H, PANEL_W)
        loop_t.append(time.time() - tl)
        if writer is not None:
            writer.write(out)
        if show:
            # the window opens with the first finished frame, so it never shows an empty canvas
            cv2.imshow(window, cv2.resize(out, (SHOW_W, SHOW_H), interpolation=cv2.INTER_AREA))
            wait = 1
            if realtime:
                ahead = t - (time.time() - t_start)
                wait = max(1, int(ahead * 1000))
            k = cv2.waitKey(wait) & 0xFF
            if k in (ord("q"), 27):
                break
        i += 1
    cap.release()
    if writer is not None:
        writer.release()
    if show:
        # hold the final dashboard for a moment so the end state can be read
        end = time.time() + hold
        while time.time() < end:
            if cv2.waitKey(50) & 0xFF in (ord("q"), 27):
                break
        if not keep_window:
            cv2.destroyWindow(window)

    summ = stats.summary()
    summ.update({"video": os.path.basename(video), "fps": fps, "frames": i, "line": s.line,
                 "processing_fps": round(len(loop_t) / sum(loop_t), 1) if loop_t else None,
                 "inspect": s.inspect})
    if out_dir:
        with open(os.path.join(out_dir, "events.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["n", "time_s", "track_id", "status", "confidence"])
            for n, e in enumerate(stats.events, 1):
                w.writerow([n, f"{e.t:.2f}", e.track_id, e.status, f"{e.confidence:.3f}"])
        json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    return summ


def _dist_to_line(p, a, b):
    ax, ay = b[0] - a[0], b[1] - a[1]
    L = (ax * ax + ay * ay) ** 0.5 or 1.0
    return abs(ax * (p[1] - a[1]) - ay * (p[0] - a[0])) / L
