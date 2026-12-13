import numpy as np

from factoryeye.inspector import VoteBook, crop


def test_confident_reject():
    v = VoteBook(reject_conf=0.75, min_votes=3)
    for _ in range(4):
        v.add(1, [0.05, 0.9, 0.05])
    assert v.decide(1)[0] == "no_cap"


def test_unsure_reject_falls_back_to_good():
    v = VoteBook(reject_conf=0.75, min_votes=3)
    for p in ([0.3, 0.6, 0.1], [0.4, 0.5, 0.1], [0.3, 0.6, 0.1]):
        v.add(1, p)
    assert v.decide(1)[0] == "good"


def test_too_few_votes_is_good():
    v = VoteBook(reject_conf=0.75, min_votes=3)
    v.add(1, [0.0, 0.0, 1.0])
    assert v.decide(1)[0] == "good"


def test_no_votes_is_unchecked_and_drop():
    v = VoteBook()
    assert v.decide(7) == ("unchecked", 0.0)
    v.add(7, [1, 0, 0])
    assert v.decide(7)[0] == "good"
    v.drop(7)
    assert v.decide(7) == ("unchecked", 0.0)


def test_crop_bounds():
    f = np.zeros((100, 100, 3), np.uint8)
    assert crop(f, (10, 10, 40, 80)).shape[0] > 0
    assert crop(f, (10, 10, 12, 14)) is None
