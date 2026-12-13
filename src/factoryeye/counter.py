"""Counting line logic: every tracked bottle is counted once, when its centre crosses the line."""
from dataclasses import dataclass, field


def side(p, a, b):
    """Signed area: >0 on one side of the line a->b, <0 on the other."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def within_segment(p, a, b, margin=0.0):
    """True if the projection of p falls on the segment a-b (with a margin as a fraction of its length)."""
    ax, ay = b[0] - a[0], b[1] - a[1]
    L2 = ax * ax + ay * ay
    if L2 == 0:
        return False
    t = ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / L2
    return -margin <= t <= 1 + margin


@dataclass
class Track:
    last_side: float = 0.0
    hits: int = 0
    counted: bool = False


@dataclass
class LineCounter:
    """Counts tracks whose centre moves from one side of the line to the other.

    direction: +1 counts only crossings from the negative to the positive side,
               -1 only the reverse, 0 counts both.
    min_hits:  a track must have been seen this many times before it can count,
               which filters one-frame false detections.
    """
    a: tuple
    b: tuple
    direction: int = 0
    min_hits: int = 2
    margin: float = 0.05
    tracks: dict = field(default_factory=dict)
    total: int = 0

    def update(self, tid, centre):
        """Feed one observation. Returns True if this observation completes a crossing."""
        s = side(centre, self.a, self.b)
        t = self.tracks.get(tid)
        if t is None:
            self.tracks[tid] = Track(last_side=s, hits=1)
            return False
        t.hits += 1
        crossed = False
        if not t.counted and t.last_side != 0 and s != 0 and (t.last_side > 0) != (s > 0):
            dir_ok = self.direction == 0 or (self.direction > 0 and s > 0) or (self.direction < 0 and s < 0)
            if dir_ok and t.hits >= self.min_hits and within_segment(centre, self.a, self.b, self.margin):
                t.counted = True
                self.total += 1
                crossed = True
        if s != 0:
            t.last_side = s
        return crossed

    def forget(self, alive_ids):
        """Drop state of tracks that are no longer alive (keeps memory bounded)."""
        for k in list(self.tracks):
            if k not in alive_ids and self.tracks[k].counted:
                del self.tracks[k]
