"""Counting accuracy against hand counts.

configs/ground_truth.yaml holds, per clip, the number of bottles that cross the counting line,
counted by hand frame by frame, and the frame where each one crosses. Two scores are reported:

* count accuracy: 1 - |counted - true| / true, the number a line manager reads off the screen;
* event matching: every count is matched to a hand-counted crossing within `tol` seconds, so a
  missed bottle and a double count cannot cancel each other out.
"""
import csv
import json
import os

import yaml


def match_events(pred_t, true_t, tol=0.5):
    """Greedy one-to-one matching of predicted and true crossing times. Returns (tp, fp, fn)."""
    used = set()
    tp = 0
    for p in sorted(pred_t):
        best, bd = None, tol
        for j, t in enumerate(true_t):
            if j not in used and abs(p - t) <= bd:
                best, bd = j, abs(p - t)
        if best is not None:
            used.add(best)
            tp += 1
    return tp, len(pred_t) - tp, len(true_t) - tp


def _times(run_dir):
    p = os.path.join(run_dir, "events.csv")
    if not os.path.exists(p):
        return None
    with open(p, newline="") as fh:
        return [float(r["time_s"]) for r in csv.DictReader(fh)]


def evaluate(runs_dir, truth_path, tol=0.5):
    truth = yaml.safe_load(open(truth_path))
    rows = []
    T = P = E = TP = FP = FN = 0
    for clip, gt in truth["clips"].items():
        d = os.path.join(runs_dir, clip)
        p = os.path.join(d, "summary.json")
        if not os.path.exists(p):
            rows.append(f"| {clip} | {gt['count']} | not run | | | | | |")
            continue
        pred = json.load(open(p))["total"]
        err = pred - gt["count"]
        acc = 100.0 * (1 - abs(err) / gt["count"]) if gt["count"] else 0.0
        times = _times(d)
        if times is not None and gt.get("frames"):
            fps = float(gt.get("fps", 25))
            tp, fp, fn = match_events(times, [f / fps for f in gt["frames"]], tol)
            TP, FP, FN = TP + tp, FP + fp, FN + fn
            match = f"{tp} | {fp} | {fn}"
        else:
            match = " | | "
        rows.append(f"| {clip} | {gt['count']} | {pred} | {err:+d} | {acc:.1f}% | {match} |")
        T, P, E = T + gt["count"], P + pred, E + abs(err)
    head = ("| Clip | Hand count | FactoryEye | Error | Count accuracy | Matched | Extra | Missed |\n"
            "|---|---|---|---|---|---|---|---|")
    overall = 100.0 * (1 - E / T) if T else 0.0
    rows.append(f"| **All** | **{T}** | **{P}** | {P - T:+d} | **{overall:.1f}%** | {TP} | {FP} | {FN} |")
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    foot = f"\nEvent matching within {tol} s: precision {100 * prec:.1f}%, recall {100 * rec:.1f}%."
    return head + "\n" + "\n".join(rows) + "\n" + foot
