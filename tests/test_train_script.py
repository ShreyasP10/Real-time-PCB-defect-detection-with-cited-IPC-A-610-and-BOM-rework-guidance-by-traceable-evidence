"""Item-6 train script units: dataset discovery + data.yaml generation (no training in CI).
Run: pytest tests/test_train_script.py -q"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
import pytest
from train import build_data_yaml, count_split, find_dataset


def _layout(tmp_path):
    for split, n in (("train", 3), ("val", 1), ("test", 1)):
        d = tmp_path / "images" / split; d.mkdir(parents=True)
        for i in range(n):
            (d / f"img{i}.jpg").write_bytes(b"x")
    return tmp_path


def test_build_data_yaml_and_counts(tmp_path):
    root = _layout(tmp_path)
    y = build_data_yaml(root)
    text = y.read_text(encoding="utf-8")
    assert "train: images/train" in text and "nc: 9" in text and "2: solder_bridge" in text
    assert count_split(root, "train") == 3 and count_split(root, "test") == 1


def test_find_dataset_prefers_existing_yaml(tmp_path):
    root = _layout(tmp_path / "ds")
    custom = root / "data.yaml"; custom.write_text("nc: 9\nnames: [a]\n", encoding="utf-8")
    found_root, found_yaml = find_dataset(root)
    assert found_yaml == custom


def test_find_dataset_generates_when_missing(tmp_path):
    root = _layout(tmp_path / "ds2")
    found_root, found_yaml = find_dataset(root)
    assert found_root == root and found_yaml.exists()
