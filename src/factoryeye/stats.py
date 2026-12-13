"""Line statistics: running totals, throughput and the line stop alert."""
from collections import deque
from dataclasses import dataclass, field

STATUSES = ("good", "no_cap", "low_fill")   # classifier classes
REJECTS = ("no_cap", "low_fill")
UNCHECKED = "unchecked"                      # counted, but too small in frame (or check off) to judge


@dataclass
class Event:
    t: float          # seconds since start of the video
    track_id: int
    status: str       # good / no_cap / low_fill / unchecked
    confidence: float


@dataclass
class LineStats:
    stop_after: float = 4.0       # seconds without a bottle before the line counts as stopped
    window: float = 60.0          # throughput window in seconds
    bin_s: float = 2.0            # chart bin width in seconds
    events: list = field(default_factory=list)
    counts: dict = field(default_factory=lambda: {s: 0 for s in (*STATUSES, UNCHECKED)})
    stops: list = field(default_factory=list)   # [start, end or None]
    _recent: deque = field(default_factory=deque)
    now: float = 0.0

    def add(self, ev: Event):
        self.events.append(ev)
        self.counts[ev.status] = self.counts.get(ev.status, 0) + 1
        self._recent.append(ev.t)
        if self.stops and self.stops[-1][1] is None:
            self.stops[-1][1] = ev.t

    def tick(self, t):
        """Advance the clock. Opens a stop period when nothing has passed for `stop_after` seconds."""
        self.now = t
        while self._recent and self._recent[0] < t - self.window:
            self._recent.popleft()
        last = self.events[-1].t if self.events else 0.0
        if t - last >= self.stop_after and (not self.stops or self.stops[-1][1] is not None):
            self.stops.append([last, None])

    @property
    def total(self):
        return sum(self.counts.values())

    @property
    def rejects(self):
        return sum(self.counts.get(s, 0) for s in REJECTS)

    @property
    def stopped(self):
        return bool(self.stops) and self.stops[-1][1] is None

    @property
    def idle_for(self):
        last = self.events[-1].t if self.events else 0.0
        return max(0.0, self.now - last)

    def throughput_per_min(self):
        """Bottles per minute over the last `window` seconds (or since the start, if shorter)."""
        span = min(self.window, self.now)
        if span < 1.0:
            return 0.0
        return len(self._recent) * 60.0 / span

    def average_per_min(self):
        return self.total * 60.0 / self.now if self.now >= 1.0 else 0.0

    def bins(self):
        """Bottles per bin over the whole run, for the chart."""
        n = int(self.now // self.bin_s) + 1
        out = [0] * n
        for e in self.events:
            out[min(n - 1, int(e.t // self.bin_s))] += 1
        return out

    def summary(self):
        return {
            "seconds": round(self.now, 2),
            "total": self.total,
            "counts": dict(self.counts),
            "rejects": self.rejects,
            "average_per_min": round(self.average_per_min(), 1),
            "stops": [[round(a, 2), None if b is None else round(b, 2)] for a, b in self.stops],
        }
