"""Item-5 batch eval helpers: greedy matching, AP, per-image focus FER (synthetic, no weights).
Run: pytest tests/test_batch_eval.py -q"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
import pytest
from batch_eval import _ap50, _match_ranked, summarize
from detect_eval import _iou

BRIDGE, MISSING = 2, 4


def test_iou_and_ap50_sanity():
    assert _iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert _ap50([1, 1], 2) == 1.0
    assert _ap50([0, 0], 2) == 0.0
    assert _ap50([1, 0, 1], 2) == pytest.approx(5 / 6, abs=1e-3)


def test_match_ranked_greedy_unique():
    gt = {0: [[0, 0, 10, 10], [20, 20, 30, 30]]}
    ranked = [(0.9, [0, 0, 10, 10], 0), (0.8, [0, 0, 10, 10], 0), (0.7, [20, 20, 30, 30], 0)]
    assert _match_ranked(ranked, gt, 2) == [1, 0, 1]  # duplicate box cannot double-match


def test_summarize_focus_fer_escapes_when_no_tp():
    gt = {0: {BRIDGE: [[0, 0, 10, 10]]}, 1: {MISSING: [[5, 5, 15, 15]]}}
    good = {0: [(BRIDGE, 0.9, [0, 0, 10, 10])], 1: [(MISSING, 0.9, [5, 5, 15, 15])]}
    bad = {0: [(BRIDGE, 0.9, [100, 100, 110, 110])], 1: []}  # wrong place / nothing
    g = summarize(good, gt)
    assert g["solder_bridge"]["R@0.25"] == 1.0 and g["_fer_focus"]["FER"] == 0.0
    b = summarize(bad, gt)
    assert b["_fer_focus"] == {"defective_images": 2, "escapes": 2, "FER": 1.0, "escape_images": [0, 1]}
    low = summarize({0: [(BRIDGE, 0.1, [0, 0, 10, 10])], 1: []}, gt)  # below operating conf
    assert low["_fer_focus"]["escapes"] == 2  # sub-threshold detections do not save a board
