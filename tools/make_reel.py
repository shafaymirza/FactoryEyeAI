"""Build the short demo video (about 30 s) from real footage.

Each shot runs through the same detector, tracker, line counter and line statistics as the app
(`factoryeye.counter`, `factoryeye.stats`, `bytetrack_fastline.yaml`), and the panel only shows what they
return. The panel is drawn larger and simpler than the app dashboard so it can be read on a phone.

    python tools/make_reel.py --out release/FactoryEyeAI_demo.mp4
"""
import argparse
import os
import pickle
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from factoryeye.counter import LineCounter  # noqa: E402
from factoryeye.render import AMBER, BG, BLUE, CARD, GREEN, GRID, MUTED, RED, TEXT, _font, bgr  # noqa: E402
from factoryeye.stats import UNCHECKED, Event, LineStats  # noqa: E402

W, H, FPS, PANEL = 1920, 1080, 30, 520
VW = W - PANEL
PET = "data/footage/src2/t-3B_AgCQyU.mp4"
PESTO = "data/footage/src2/bWdO10wH0QM.mp4"
BREW = "data/footage/raw/38806022.mp4"
ORIENT = "data/footage/src/XvndR1MhcNQ.mp4"
C_PET = "Video: PET Technologies, YouTube, CC BY"
C_PESTO = "Video: PESTOPACK, YouTube, CC BY"
C_BREW = "Video: Kiwi and Camera, Pexels"
C_ORIENT = "Video: Michael Stapf, YouTube, CC BY"
PHOTOS = "data/raw/water-bottle-defect-level-detection-dataset"
DETECTOR = os.path.join(ROOT, "weights/bottle_yolo11n.pt")


# ------------------------------------------------------------------ run the app's pipeline on a frame range
def analyse(name, path, f0, f1, line=None, cache="runs/reel"):
    os.makedirs(cache, exist_ok=True)
    pk = f"{cache}/{name}.pkl"
    key = (path, f0, f1, line)
    if os.path.exists(pk):
        d = pickle.load(open(pk, "rb"))
        if d["key"] == key:
            return d
    from ultralytics import YOLO
    cap = cv2.VideoCapture(path)
    fps, w, h = cap.get(5), cap.get(3), cap.get(4)
    cap.set(1, f0)
    model = YOLO(DETECTOR)
    lc = LineCounter((line[0] * w, line[1] * h), (line[2] * w, line[3] * h), min_hits=2) if line else None
    boxes, events = [], []
    for i in range(f1 - f0):
        ok, f = cap.read()
        if not ok:
            break
        r = model.track(f, persist=True, tracker=os.path.join(ROOT, "src/factoryeye/bytetrack_fastline.yaml"),
                        imgsz=640, conf=0.20, iou=0.6, verbose=False)[0]
        bx = []
        if r.boxes.id is not None:
            for t, (x1, y1, x2, y2) in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist()):
                bx.append((t, x1, y1, x2, y2))
                if lc and lc.update(t, ((x1 + x2) / 2, (y1 + y2) / 2)):
                    events.append((i, t))
        boxes.append(bx)
    d = {"key": key, "path": path, "f0": f0, "fps": fps, "line": line, "boxes": boxes, "events": events}
    pickle.dump(d, open(pk, "wb"))
    print(f"{name}: {len(boxes)} frames, {len(events)} counted", flush=True)
    return d


# ------------------------------------------------------------------ drawing
F = {k: _font(*v) for k, v in {
    "brand": (40, True), "num": (190, True), "rate": (84, True), "lab": (30,), "labb": (30, True), "row": (28,),
    "small": (21,), "cap": (56, True), "hook": (104, True), "hook2": (46,), "end": (96, True), "end2": (44,),
    "endb": (44, True), "card": (46, True)}.items()}


def to_pil(a):
    return Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))


def to_cv(im):
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def draw_boxes(img, boxes, sc, ox, oy, counted, flash, line=None, glow=0.0):
    over = img.copy()
    for t, x1, y1, x2, y2 in boxes:
        if t in flash:
            cv2.rectangle(over, (int(x1 * sc - ox), int(y1 * sc - oy)), (int(x2 * sc - ox), int(y2 * sc - oy)), bgr(GREEN), -1)
    img[:] = cv2.addWeighted(over, 0.35, img, 0.65, 0)
    for t, x1, y1, x2, y2 in boxes:
        p, q = (int(x1 * sc - ox), int(y1 * sc - oy)), (int(x2 * sc - ox), int(y2 * sc - oy))
        col = bgr(GREEN) if t in counted else (245, 245, 245)
        cv2.rectangle(img, p, q, (20, 20, 20), 6, cv2.LINE_AA)
        cv2.rectangle(img, p, q, col, 3, cv2.LINE_AA)
    if line:
        a, b = (int(line[0] - ox), int(line[1] - oy)), (int(line[2] - ox), int(line[3] - oy))
        cv2.line(img, a, b, (15, 15, 15), 13, cv2.LINE_AA)
        cv2.line(img, a, b, bgr(GREEN) if glow > 0 else bgr(BLUE), 7, cv2.LINE_AA)


def caption(im, text, note=None, tag=None):
    d = ImageDraw.Draw(im)
    tw = int(d.textlength(text, font=F["cap"]))
    hh = 150 if note else 108
    y = H - 48 - hh
    w2 = max(tw, int(d.textlength(note, font=F["row"])) if note else 0)
    d.rounded_rectangle((44, y, 44 + w2 + 64, y + hh), radius=20, fill=BG)
    d.rounded_rectangle((44, y, 54, y + hh), radius=5, fill=BLUE)
    d.text((80, y + 14), text, font=F["cap"], fill=TEXT)
    if note:
        d.text((80, y + 94), note, font=F["row"], fill=MUTED)
    if tag:
        tw = int(d.textlength(tag, font=F["row"]))
        d.rounded_rectangle((44, 40, 44 + tw + 40, 92), radius=14, fill=BG)
        d.text((64, 46), tag, font=F["row"], fill=MUTED)


def panel(stats, title, credit, pulse):
    im = Image.new("RGB", (PANEL, H), BG)
    d = ImageDraw.Draw(im)
    x, w = 36, PANEL - 72
    d.text((x, 34), "FactoryEye", font=F["brand"], fill=TEXT)
    d.text((x, 88), title, font=F["row"], fill=MUTED)
    stop = stats.stopped
    d.rounded_rectangle((x, 142, x + w, 206), radius=16, fill=RED if stop else (28, 66, 45))
    txt = "LINE STOP" if stop else "RUNNING"
    d.text((x + (w - d.textlength(txt, font=F["labb"])) / 2, 151), txt, font=F["labb"], fill=(255, 255, 255) if stop else GREEN)
    d.rounded_rectangle((x, 226, x + w, 530), radius=18, fill=CARD)
    d.text((x + 26, 244), "Bottles counted", font=F["lab"], fill=MUTED)
    d.text((x + 22, 272), str(stats.total), font=F["num"], fill=GREEN if pulse else TEXT)
    d.rounded_rectangle((x, 550, x + w, 716), radius=18, fill=CARD)
    d.text((x + 26, 564), "Bottles per minute", font=F["lab"], fill=MUTED)
    rate = f"{stats.throughput_per_min():.0f}" if stats.total >= 2 else "..."
    d.text((x + 26, 600), rate, font=F["rate"], fill=BLUE)
    d.rounded_rectangle((x, 736, x + w, 990), radius=18, fill=CARD)
    if stats.now > 8:     # long run: throughput history
        d.text((x + 26, 750), "Bottles per 2 s", font=F["lab"], fill=MUTED)
        bins = stats.bins()[-16:]
        top, y0, y1 = max(bins + [4]), 806, 966
        for k in range(4):
            gy = y1 - (y1 - y0) * k / 3
            d.line((x + 26, gy, x + w - 26, gy), fill=GRID)
        bw = (w - 52) / 16
        for k, v in enumerate(bins):
            if v:
                d.rectangle((x + 26 + k * bw + 2, y1 - (y1 - y0) * v / top, x + 26 + (k + 1) * bw - 3, y1), fill=BLUE)
    else:                 # short run: the crossings themselves
        d.text((x + 26, 750), "Latest crossings", font=F["lab"], fill=MUTED)
        for k, (n, e) in enumerate(list(enumerate(stats.events, 1))[-4:][::-1]):
            yy = 800 + k * 45
            d.text((x + 26, yy), f"Bottle {n}", font=F["row"], fill=TEXT if k else GREEN)
            t = f"{e.t:.1f} s"
            d.text((x + w - 26 - d.textlength(t, font=F["row"]), yy), t, font=F["row"], fill=MUTED)
    d.text((x, 1022), credit, font=F["small"], fill=MUTED)
    return to_cv(im)


# ------------------------------------------------------------------ segments (generators of 1920x1080 frames)
def shot(d, title, credit, cap_text, start=0.0, end=None, speed=1.0, x0=None, stop_after=4.0, note=None, hold=0.0,
         stop_text=None, tag=None, zoom=1.0, y0=0):
    """A counting shot: video on the left, live numbers on the right. start/end are seconds in the analysed range."""
    cap = cv2.VideoCapture(d["path"])
    fps, w, h = d["fps"], cap.get(3), cap.get(4)
    sc = H / h * zoom
    ox = int((w * sc - VW) / 2) if x0 is None else x0
    line = [d["line"][0] * w * sc, d["line"][1] * h * sc, d["line"][2] * w * sc, d["line"][3] * h * sc]
    stats, ev, fed = LineStats(stop_after=stop_after), d["events"], 0
    n_src = len(d["boxes"])
    end = n_src / fps if end is None else end
    n_out = int(round((end - start) / speed * FPS))
    cur, frame, counted, last_t = -1, None, set(), -9
    img = None
    for k in range(n_out):
        i = min(n_src - 1, int((start + k / FPS * speed) * fps))
        if cur < 0:
            cap.set(1, d["f0"] + i)
            cur = i - 1
        while cur < i:
            ok, g = cap.read()
            cur += 1
            frame = g if ok else frame
        while fed < len(ev) and ev[fed][0] <= i:
            stats.tick(ev[fed][0] / fps)
            stats.add(Event(ev[fed][0] / fps, ev[fed][1], UNCHECKED, 0.0))
            counted.add(ev[fed][1])
            last_t = ev[fed][0] / fps
            fed += 1
        stats.tick(i / fps)
        recent = (i / fps - last_t) / speed < 0.22
        flash = {t for f, t in ev[:fed] if (i - f) / fps / speed < 0.3}
        v = cv2.resize(frame, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_CUBIC)[y0:y0 + H, ox:ox + VW].copy()
        draw_boxes(v, d["boxes"][i], sc, ox, y0, counted, flash, line, recent)
        img = np.full((H, W, 3), bgr(BG), np.uint8)
        img[:, :v.shape[1]] = v
        im = to_pil(img)
        stopped = stats.stopped and stop_text
        caption(im, stop_text if stopped else cap_text, None if stopped else note, tag)
        img = to_cv(im)
        img[:, VW:] = panel(stats, title, credit, recent)
        yield img
    for _ in range(int(hold * FPS)):
        yield img


def hook(shots, title, sub, credit):
    """Full-screen opening: detections only, no counting."""
    for d, speed in shots:
        cap = cv2.VideoCapture(d["path"])
        cap.set(1, d["f0"])
        n, cur, frame = len(d["boxes"]), -1, None
        for k in range(int(n / d["fps"] / speed * FPS)):
            i = min(n - 1, int(k / FPS * speed * d["fps"]))
            while cur < i:
                _, frame = cap.read()
                cur += 1
            v = cv2.resize(frame, (W, H), interpolation=cv2.INTER_CUBIC)
            draw_boxes(v, d["boxes"][i], W / frame.shape[1], 0, 0, {b[0] for b in d["boxes"][i]}, set())
            g = np.ones((H, 1, 1), np.float32)
            g[H // 2:, 0, 0] = np.linspace(1, 0.12, H - H // 2)
            im = to_pil((v * g).astype(np.uint8))
            dr = ImageDraw.Draw(im)
            dr.text((70, 795), title, font=F["hook"], fill=TEXT, stroke_width=3, stroke_fill=BG)
            dr.text((76, 925), sub, font=F["hook2"], fill=(205, 212, 220), stroke_width=2, stroke_fill=BG)
            dr.text((W - 40 - dr.textlength(credit, font=F["small"]), 1034), credit, font=F["small"], fill=MUTED)
            yield to_cv(im)


def quality(names, seconds=4.0):
    """Cap and fill check on held-out test photos (one per class), with the classifier's real output."""
    from factoryeye.inspector import Inspector, crop
    from factoryeye.stats import STATUSES
    insp = Inspector(os.path.join(ROOT, "weights/quality_yolo11s-cls.pt"))
    label = {"good": ("Good", GREEN), "no_cap": ("No cap", AMBER), "low_fill": ("Low fill", RED)}
    cards = []
    for n in names:
        im = cv2.imread(f"{PHOTOS}/images/val/{n}")
        h, w = im.shape[:2]
        rows = [list(map(float, r.split())) for r in open(f"{PHOTOS}/labels/val/{os.path.splitext(n)[0]}.txt")]
        v = next(r for r in rows if int(r[0]) in (0, 1))[1:]   # classes 0 and 1 are whole bottles
        if len(v) > 4:
            p = np.array(v).reshape(-1, 2)
            a, b = p.min(0), p.max(0)
            v = [*(a + b) / 2, *(b - a)]
        x1, y1, x2, y2 = (v[0] - v[2] / 2) * w, (v[1] - v[3] / 2) * h, (v[0] + v[2] / 2) * w, (v[1] + v[3] / 2) * h
        q = insp([crop(im, (x1, y1, x2, y2))])[0]
        st = STATUSES[int(q.argmax())]
        bh = (y2 - y1) * 1.12
        cy, cx = (y1 + y2) / 2, (x1 + x2) / 2
        M = np.float32([[700 / bh, 0, 260 - cx * 700 / bh], [0, 700 / bh, 350 - cy * 700 / bh]])
        c = cv2.warpAffine(im, M, (520, 700), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        s = 700 / bh
        box = [int((x1 - cx) * s + 260), int((y1 - cy) * s + 350), int((x2 - cx) * s + 260), int((y2 - cy) * s + 350)]
        print(n, st, round(float(q.max()), 3), flush=True)
        cards.append((c, box, *label[st]))
    for k in range(int(seconds * FPS)):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        t = "Checks caps and fill level too"
        d.text(((W - d.textlength(t, font=F["cap"])) / 2, 42), t, font=F["cap"], fill=TEXT)
        t = "89.6% correct on 221 test photos. Photo test, not yet proven on a moving line."
        d.text(((W - d.textlength(t, font=F["lab"])) / 2, 1004), t, font=F["lab"], fill=MUTED)
        for j, (c, box, lab, col) in enumerate(cards):
            x = 130 + j * 570
            c = c.copy()
            on = k >= 8 + j * 12
            if on:
                cv2.rectangle(c, tuple(box[:2]), tuple(box[2:]), bgr(col), 5, cv2.LINE_AA)
            im.paste(to_pil(c), (x, 140))
            d.rounded_rectangle((x, 856, x + 520, 966), radius=18, fill=col if on else CARD)
            if on:
                d.text((x + (520 - d.textlength(lab, font=F["card"])) / 2, 878), lab, font=F["card"], fill=(15, 15, 15))
        yield to_cv(im)


def end_card(seconds=3.6):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    rows = [("FactoryEye", "brand", MUTED, 190), ("200 of 220 bottles", "end", TEXT, 262), ("matched to a frame by frame hand count", "end2", TEXT, 390),
            ("1 false count, on 3 lines it never trained on", "end2", MUTED, 452),
            ("YOLO11 and ByteTrack, running on a laptop CPU", "end2", BLUE, 600),
            ("github.com/shafaymirza/FactoryEyeAI", "endb", TEXT, 740)]
    for t, f, c, y in rows:
        d.text(((W - d.textlength(t, font=F[f])) / 2, y), t, font=F[f], fill=c)
    d.text((60, 1020), "Footage: PET Technologies, PESTOPACK, Michael Stapf (YouTube, CC BY), Kiwi and Camera (Pexels)",
           font=F["small"], fill=MUTED)
    a = to_cv(im)
    for _ in range(int(seconds * FPS)):
        yield a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="release/FactoryEyeAI_demo.mp4")
    ap.add_argument("--crf", default="19")
    a = ap.parse_args()
    n_frames = lambda p: int(cv2.VideoCapture(p).get(7))  # noqa: E731
    lab = analyse("labelled", PET, 5113, 5169)
    gold = analyse("golden", PET, 4643, 4667)
    yel = analyse("yellow", PET, 5066, 5113)
    fill = analyse("filler", PET, 4337, 4481, (.6, .3, .6, .95))
    star = analyse("capper", PESTO, 3038, 3210, (.62, .5, .62, 1.0))
    brew = analyse("brewery", BREW, 0, n_frames(BREW), (.64, .35, .64, .80))
    orie = analyse("orienter", ORIENT, 0, n_frames(ORIENT), (.74, .15, .74, .90))
    segs = [
        hook([(lab, .6), (gold, .5), (yel, .75)], "Every bottle. Counted once.", "One camera watching a real production line", "Slow motion. " + C_PET),
        shot(fill, "Filling machine", C_PET, "Follows each bottle to the line", speed=.65, x0=90, tag="Slow motion"),
        shot(star, "Capping machine", C_PESTO, "Counts it once as it crosses", x0=330, end=5.0),
        shot(brew, "Brewery conveyor", C_BREW, "71 counted, 71 by hand", start=8.6, zoom=1.7, x0=1130, y0=430,
             note="Checked frame by frame, at about 340 bottles a minute"),
        shot(orie, "Bottle orienter", C_ORIENT, "88 counted, 88 by hand", start=26.8, x0=330, stop_after=1.2, hold=1.3,
             stop_text="Line stops, the alert fires"),
        quality(["good_0023_20260210_123325.jpg", "no_cap_0089_20260210_145404.jpg", "underfilled_0079_20260210_144138.jpg"]),
        end_card(),
    ]
    vf = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", a.crf, "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    X, n, tail = 6, 0, []          # 6-frame cross fade between segments
    for s in segs:
        fr = []
        for j, f in enumerate(s):
            if j < len(tail):
                al = (j + 1) / (len(tail) + 1)
                f = cv2.addWeighted(f, al, tail[j], 1 - al, 0)
            fr.append(f)
            if len(fr) > X:
                vf.stdin.write(fr.pop(0).tobytes())
                n += 1
        tail = fr
        print(f"  segment ends near {n / FPS:.1f} s", flush=True)
    for f in tail:
        vf.stdin.write(f.tobytes())
        n += 1
    vf.stdin.close()
    vf.wait()
    print(f"{a.out}: {n / FPS:.1f} s")


if __name__ == "__main__":
    main()
