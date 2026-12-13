import pytest

from factoryeye.stats import Event, LineStats


def feed(stats, times, status="good", end=None):
    t = 0.0
    for ev in times:
        while t < ev:
            stats.tick(t)
            t = round(t + 0.1, 2)
        stats.add(Event(ev, int(ev * 10), status, 0.9))
    for k in range(int(((end or t) - t) * 10) + 1):
        stats.tick(round(t + k / 10, 2))


def test_totals_and_rejects():
    s = LineStats()
    s.add(Event(1.0, 1, "good", 0.9))
    s.add(Event(1.5, 2, "no_cap", 0.9))
    s.add(Event(2.0, 3, "low_fill", 0.9))
    assert s.total == 3 and s.rejects == 2
    assert s.counts == {"good": 1, "no_cap": 1, "low_fill": 1, "unchecked": 0}
    s.add(Event(2.5, 4, "unchecked", 0.0))
    assert s.total == 4 and s.rejects == 2


def test_throughput():
    s = LineStats()
    feed(s, [i * 0.5 for i in range(1, 21)], end=10.0)   # 20 bottles in 10 s
    assert s.throughput_per_min() == pytest.approx(120, rel=0.02)
    assert s.average_per_min() == pytest.approx(120, rel=0.02)


def test_stop_alert_opens_and_closes():
    s = LineStats(stop_after=2.0)
    feed(s, [0.5, 1.0], end=4.0)
    assert s.stopped and s.idle_for >= 2.9
    s.add(Event(4.2, 9, "good", 0.9))
    assert not s.stopped
    assert s.stops == [[1.0, 4.2]]


def test_no_stop_while_running():
    s = LineStats(stop_after=2.0)
    feed(s, [0.5 * i for i in range(1, 12)], end=6.0)
    assert s.stops == []


def test_bins():
    s = LineStats(bin_s=2.0)
    feed(s, [0.5, 1.0, 2.5, 5.0], end=5.5)
    assert s.bins() == [2, 1, 1]
