import json

import yaml

from factoryeye.config import Settings
from factoryeye.evaluate import evaluate, match_events


def test_evaluate_table(tmp_path):
    (tmp_path / "runs" / "a").mkdir(parents=True)
    json.dump({"total": 9}, open(tmp_path / "runs" / "a" / "summary.json", "w"))
    yaml.safe_dump({"clips": {"a": {"count": 10}, "b": {"count": 5}}}, open(tmp_path / "gt.yaml", "w"))
    table = evaluate(str(tmp_path / "runs"), str(tmp_path / "gt.yaml"))
    assert "| a | 10 | 9 | -1 | 90.0% |" in table
    assert "not run" in table


def test_settings_load(tmp_path):
    yaml.safe_dump({"defaults": {"imgsz": 512}, "clips": {"c1": {"line": [0.1, 0, 0.1, 1], "inspect": False}}},
                   open(tmp_path / "l.yaml", "w"))
    s = Settings.load(str(tmp_path / "l.yaml"), "c1", stride=2, imgsz=None)
    assert s.imgsz == 512 and s.stride == 2 and s.inspect is False and s.line[0] == 0.1


def test_match_events_does_not_cancel_errors():
    # one miss and one false count: totals agree, matching does not
    tp, fp, fn = match_events([1.0, 2.0, 9.0], [1.1, 2.1, 3.0])
    assert (tp, fp, fn) == (2, 1, 1)
