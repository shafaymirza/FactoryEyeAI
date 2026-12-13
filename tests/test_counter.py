from factoryeye.counter import LineCounter, side, within_segment


def walk(counter, tid, xs, y=50):
    return [counter.update(tid, (x, y)) for x in xs]


def test_side_sign():
    a, b = (0, 0), (0, 10)
    assert side((5, 5), a, b) < 0 < side((-5, 5), a, b)


def test_within_segment():
    a, b = (0, 0), (0, 100)
    assert within_segment((3, 50), a, b)
    assert not within_segment((3, 150), a, b)
    assert within_segment((3, 103), a, b, margin=0.05)


def test_counts_each_bottle_once():
    c = LineCounter((100, 0), (100, 100))
    hits = walk(c, 1, [80, 90, 95, 105, 110, 95, 105, 120])
    assert sum(hits) == 1
    assert c.total == 1


def test_two_bottles_two_counts():
    c = LineCounter((100, 0), (100, 100))
    walk(c, 1, [90, 95, 105])
    walk(c, 2, [92, 98, 103])
    assert c.total == 2


def test_min_hits_filters_flicker():
    c = LineCounter((100, 0), (100, 100), min_hits=3)
    assert walk(c, 1, [95, 105]) == [False, False]
    assert c.total == 0


def test_direction_filter():
    c = LineCounter((100, 0), (100, 100), direction=1)
    walk(c, 1, [90, 110])   # moving right
    walk(c, 2, [110, 90])   # moving left
    assert c.total == 1


def test_outside_segment_is_ignored():
    c = LineCounter((100, 0), (100, 100))
    walk(c, 1, [90, 110], y=300)
    assert c.total == 0
