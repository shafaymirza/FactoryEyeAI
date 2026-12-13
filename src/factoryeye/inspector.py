"""Quality check of each bottle: a small image classifier looks at every crop of a track,
and the votes are pooled so one bad frame cannot flag a good bottle."""
from collections import defaultdict

import numpy as np

from .stats import STATUSES, UNCHECKED


class VoteBook:
    """Accumulates class probabilities per track and decides a status once the bottle is counted."""

    def __init__(self, reject_conf=0.75, min_votes=3):
        self.reject_conf = reject_conf
        self.min_votes = min_votes
        self.sums = defaultdict(lambda: np.zeros(len(STATUSES)))
        self.n = defaultdict(int)

    def add(self, tid, probs):
        self.sums[tid] += np.asarray(probs, dtype=float)
        self.n[tid] += 1

    def decide(self, tid):
        """Returns (status, confidence). A reject needs enough votes and a high mean probability;
        otherwise the bottle is reported as good. A bottle that was never seen large enough to
        judge is reported as unchecked."""
        n = self.n.get(tid, 0)
        if n == 0:
            return UNCHECKED, 0.0
        mean = self.sums[tid] / n
        k = int(mean.argmax())
        if STATUSES[k] != "good" and (n < self.min_votes or mean[k] < self.reject_conf):
            return "good", float(mean[0])
        return STATUSES[k], float(mean[k])

    def drop(self, tid):
        self.sums.pop(tid, None)
        self.n.pop(tid, None)


class Inspector:
    """Wraps the YOLO11 classification model. Class order in the model must match STATUSES."""

    def __init__(self, weights, imgsz=224, device="cpu"):
        from ultralytics import YOLO
        self.model = YOLO(weights, task="classify")
        self.imgsz = imgsz
        self.device = device
        names = self.model.names
        self.order = [next(i for i, n in names.items() if n == s) for s in STATUSES]

    def __call__(self, crops):
        if not crops:
            return []
        res = self.model.predict(crops, imgsz=self.imgsz, device=self.device, verbose=False)
        return [r.probs.data.cpu().numpy()[self.order] for r in res]


def crop(frame, box, pad=0.08):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    if x2 - x1 < 8 or y2 - y1 < 16:
        return None
    return frame[y1:y2, x1:x2]
