"""Drawing: box overlays on the video, and the live dashboard panel beside it."""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# BGR for OpenCV, RGB for PIL
BG = (17, 20, 24)
CARD = (27, 32, 39)
GRID = (52, 58, 66)
TEXT = (233, 236, 240)
MUTED = (150, 158, 168)
GREEN = (74, 201, 120)
AMBER = (245, 178, 60)
RED = (235, 87, 87)
BLUE = (88, 166, 255)
STATUS_RGB = {"good": GREEN, "no_cap": AMBER, "low_fill": RED, "unchecked": (200, 205, 212)}
STATUS_LABEL = {"good": "Good", "no_cap": "No cap", "low_fill": "Low fill", "unchecked": "Not checked"}


def bgr(c):
    return (c[2], c[1], c[0])


def _font(size, bold=False):
    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        for d in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu", ""):
            p = os.path.join(d, n) if d else n
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


class Fonts:
    def __init__(self, scale=1.0):
        s = scale
        self.h1 = _font(int(30 * s), True)
        self.big = _font(int(64 * s), True)
        self.kpi = _font(int(36 * s), True)
        self.lab = _font(int(17 * s))
        self.labb = _font(int(17 * s), True)
        self.small = _font(int(14 * s))


def draw_video(frame, boxes, line, statuses, counted_ids, flash_ids, roi=None):
    """boxes: list of (tid, x1, y1, x2, y2). statuses: tid -> provisional status. Draws in place."""
    h, w = frame.shape[:2]
    t = max(2, round(h / 400))
    a, b = tuple(map(int, line[:2])), tuple(map(int, line[2:]))
    if roi is not None:  # thin dashed frame around the area the detector looks at
        x1, y1, x2, y2 = roi
        for (p, q) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
            n = max(1, int(np.hypot(q[0] - p[0], q[1] - p[1]) // 24))
            for k in range(0, n, 2):
                s0 = (int(p[0] + (q[0] - p[0]) * k / n), int(p[1] + (q[1] - p[1]) * k / n))
                s1 = (int(p[0] + (q[0] - p[0]) * (k + 1) / n), int(p[1] + (q[1] - p[1]) * (k + 1) / n))
                cv2.line(frame, s0, s1, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.line(frame, a, b, (0, 0, 0), t + 4, cv2.LINE_AA)
    cv2.line(frame, a, b, bgr(BLUE), t + 1, cv2.LINE_AA)
    for tid, x1, y1, x2, y2 in boxes:
        st = statuses.get(tid, "good")
        col = bgr(STATUS_RGB[st]) if tid in counted_ids else (210, 210, 210)
        th = t + 2 if tid in flash_ids else t
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, th, cv2.LINE_AA)
        lab = f"#{tid}"
        fs = max(0.45, h / 1400)
        (tw, tht), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        y0 = max(int(y1) - 4, tht + 4)
        cv2.rectangle(frame, (int(x1), y0 - tht - 4), (int(x1) + tw + 6, y0 + 2), col, -1)
        cv2.putText(frame, lab, (int(x1) + 3, y0 - 1), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


class Dashboard:
    """Right-hand panel. Rendered with PIL so the text is clean, then pasted into the frame."""

    def __init__(self, width, height, title, source, inspect=True):
        self.w, self.h = width, height
        self.f = Fonts(height / 1080)
        self.s = height / 1080
        self.title, self.source, self.inspect = title, source, inspect

    def render(self, stats, fps_proc=None, fps_video=None):
        s = self.s
        im = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(im)
        x0, pad = int(28 * s), int(28 * s)
        W = self.w - 2 * pad
        y = int(26 * s)
        d.text((x0, y), "FactoryEye", font=self.f.h1, fill=TEXT)
        d.text((x0, y + int(40 * s)), self.title, font=self.f.lab, fill=MUTED)
        # status pill
        if stats.stopped:
            txt, col = f"LINE STOP  {stats.idle_for:.0f}s", RED
        else:
            txt, col = "RUNNING", GREEN
        tw = d.textlength(txt, font=self.f.labb)
        px2 = self.w - pad
        d.rounded_rectangle((px2 - tw - int(34 * s), y + int(4 * s), px2, y + int(38 * s)), radius=int(17 * s), fill=col)
        d.text((px2 - tw - int(17 * s), y + int(10 * s)), txt, font=self.f.labb, fill=(15, 15, 15))
        y += int(84 * s)

        # KPI row 1: total and throughput
        cw = (W - int(16 * s)) // 2
        ch = int(132 * s)
        self._card(d, x0, y, cw, ch, "Bottles counted", f"{stats.total}", TEXT, big=True)
        self._card(d, x0 + cw + int(16 * s), y, cw, ch, "Throughput, last 60 s",
                   f"{stats.throughput_per_min():.0f}/min", BLUE, big=True)
        y += ch + int(16 * s)
        # KPI row 2: per status
        n = 3
        cw3 = (W - int(16 * s) * (n - 1)) // n
        ch2 = int(96 * s)
        for i, st in enumerate(("good", "no_cap", "low_fill")):
            val = f"{stats.counts.get(st, 0)}" if self.inspect else "off"
            self._card(d, x0 + i * (cw3 + int(16 * s)), y, cw3, ch2, STATUS_LABEL[st], val, STATUS_RGB[st])
        y += ch2 + int(16 * s)
        rate = 100.0 * stats.rejects / stats.total if stats.total else 0.0
        unc = stats.counts.get("unchecked", 0)
        info = f"Reject rate {rate:.1f}%     Average {stats.average_per_min():.0f}/min     Stops {len(stats.stops)}"
        if self.inspect and unc:
            info = f"Not checked {unc} (too small in frame)     Average {stats.average_per_min():.0f}/min     Stops {len(stats.stops)}"
        if not self.inspect:
            info = f"Quality check off on this line     Average {stats.average_per_min():.0f}/min     Stops {len(stats.stops)}"
        d.text((x0, y), info, font=self.f.lab, fill=MUTED)
        y += int(38 * s)

        # chart
        chh = int(220 * s)
        d.rounded_rectangle((x0, y, x0 + W, y + chh), radius=int(10 * s), fill=CARD)
        d.text((x0 + int(16 * s), y + int(10 * s)), f"Bottles per {stats.bin_s:.0f} s", font=self.f.labb, fill=TEXT)
        bins = stats.bins()[-40:]
        top = max(4, max(bins) if bins else 4)
        cx0, cy0 = x0 + int(16 * s), y + int(44 * s)
        cx1, cy1 = x0 + W - int(16 * s), y + chh - int(30 * s)
        for k in range(0, 5):
            gy = cy1 - (cy1 - cy0) * k / 4
            d.line((cx0, gy, cx1, gy), fill=GRID, width=1)
        bw = (cx1 - cx0) / 40
        for i, v in enumerate(bins):
            if v <= 0:
                continue
            bh = (cy1 - cy0) * v / top
            d.rectangle((cx0 + i * bw + 1, cy1 - bh, cx0 + (i + 1) * bw - 2, cy1), fill=BLUE)
        for a, b in stats.stops:
            bstart = len(stats.bins()) - len(bins)
            ia = a / stats.bin_s - bstart
            ib = (stats.now if b is None else b) / stats.bin_s - bstart
            if ib < 0:
                continue
            d.rectangle((cx0 + max(0, ia) * bw, cy1 + int(4 * s), cx0 + min(40, ib) * bw, cy1 + int(9 * s)), fill=RED)
        d.text((cx0, cy1 + int(10 * s)), f"max {top}", font=self.f.small, fill=MUTED)
        y += chh + int(16 * s)

        # table of recent bottles
        d.text((x0, y), "Latest bottles", font=self.f.labb, fill=TEXT)
        y += int(30 * s)
        cols = [x0, x0 + int(80 * s), x0 + int(190 * s), x0 + int(330 * s), x0 + W - int(70 * s)]
        for c, h in zip(cols, ("No.", "Time", "Track", "Status", "Conf")):
            d.text((c, y), h, font=self.f.small, fill=MUTED)
        y += int(24 * s)
        rows = list(enumerate(stats.events, 1))[-8:][::-1]
        rh = int(30 * s)
        for k, (no, e) in enumerate(rows):
            if k % 2 == 0:
                d.rectangle((x0 - int(6 * s), y - int(3 * s), x0 + W, y + rh - int(5 * s)), fill=CARD)
            col = STATUS_RGB[e.status]
            mm, ss = divmod(e.t, 60)
            st_txt = STATUS_LABEL[e.status] if self.inspect else "Counted"
            conf = f"{e.confidence:.2f}" if self.inspect and e.status != "unchecked" else "-"
            for c, v, fc in zip(cols, (f"{no}", f"{int(mm):02d}:{ss:04.1f}", f"#{e.track_id}", st_txt, conf),
                                (TEXT, TEXT, MUTED, col if self.inspect else TEXT, MUTED)):
                d.text((c, y), v, font=self.f.lab, fill=fc)
            y += rh
        # footer
        fy = self.h - int(56 * s)
        mm, ss = divmod(stats.now, 60)
        foot = f"Video time {int(mm):02d}:{ss:04.1f}"
        if fps_proc:
            foot += f"     Processing {fps_proc:.0f} fps on a laptop CPU"
            if fps_video:
                foot += f" (video {fps_video:.0f} fps)"
        d.text((x0, fy), foot, font=self.f.small, fill=MUTED)
        d.text((x0, fy + int(22 * s)), self.source, font=self.f.small, fill=MUTED)
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)

    def _card(self, d, x, y, w, h, label, value, col, big=False):
        s = self.s
        d.rounded_rectangle((x, y, x + w, y + h), radius=int(10 * s), fill=CARD)
        d.text((x + int(16 * s), y + int(12 * s)), label, font=self.f.lab, fill=MUTED)
        d.text((x + int(16 * s), y + int(36 * s)), value, font=self.f.big if big else self.f.kpi, fill=col)


def compose(video, panel, width, height, panel_w):
    """Letterbox the video into the left part of a width x height canvas and paste the panel on the right."""
    canvas = np.full((height, width, 3), bgr(BG), np.uint8)
    vw = width - panel_w
    h, w = video.shape[:2]
    sc = min(vw / w, height / h)
    nw, nh = int(w * sc), int(h * sc)
    vid = cv2.resize(video, (nw, nh), interpolation=cv2.INTER_LINEAR)
    ox, oy = (vw - nw) // 2, (height - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = vid
    canvas[:, vw:] = panel
    return canvas
