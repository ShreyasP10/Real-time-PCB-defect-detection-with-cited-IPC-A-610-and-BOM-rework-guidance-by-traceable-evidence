"""Step-3/4 units: detection-eval IoU/GT helpers + EasyOCR preprocessing scaling (faked OCR).
Run: pytest tests/test_detect_eval_ocr.py -q"""
import importlib.util, io, os, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pcb_rag_core"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
import pytest
from detect_eval import _iou, _load_gt
from image_input import make_ocr


def test_iou_known_values():
    assert _iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert _iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert _iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)


def test_load_gt_yolo_to_xyxy(tmp_path):
    p = tmp_path / "img.txt"
    p.write_text("2 0.5 0.5 0.2 0.4\n4 0.25 0.5 0.1 0.2\n", encoding="utf-8")
    gt = _load_gt(p, 1000, 500)
    assert gt[2] == [[400.0, 150.0, 600.0, 350.0]]
    assert gt[4] == [[200.0, 200.0, 300.0, 300.0]]
    assert _load_gt(tmp_path / "missing.txt", 100, 100) == {}


def test_easyocr_preprocess_scales_boxes_back(monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    fake = types.ModuleType("easyocr")
    class FakeReader:
        def __init__(self, *a, **k): pass
        def readtext(self, img):
            return [([(20, 20), (40, 20), (40, 40), (20, 40)], "R1", 0.9)]
    fake.Reader = FakeReader
    monkeypatch.setitem(sys.modules, "easyocr", fake)
    if importlib.util.find_spec("paddleocr") is None:
        ocr = make_ocr()
        buf = io.BytesIO(); Image.new("RGB", (100, 80)).save(buf, format="PNG")
        tokens = ocr(buf.getvalue())  # 100px wide -> 2x upscale inside, coords scaled back /2
        assert tokens == [("R1", [10.0, 10.0, 20.0, 20.0])]
    else:
        pytest.skip("paddleocr installed: make_ocr prefers it over the easyocr fake")
