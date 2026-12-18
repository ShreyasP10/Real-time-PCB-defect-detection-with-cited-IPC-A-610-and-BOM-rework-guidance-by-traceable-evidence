"""Factory-intelligence core: spatial BOM, triage, SPC, corrections, eval.
Run: pytest tests/ -q"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pcb_rag_core"))
import pytest
from ingest import ingest_cpl_csv
from schemas import BoardGeometry, ComponentPlacement, DefectDetection
from spatial_bom import SpatialBOMMapper


def det(**kw):
    base = dict(board_id="SENSOR-NODE-V2", defect_type="solder_bridge", confidence=0.9,
                bbox=[412, 288, 455, 320], nearest_silkscreen=None)
    return DefectDetection(**{**base, **kw})


# --- CPL parsing (KiCad / Altium / JLCPCB header styles, unit stripping) ---
def _write(tmp_path, name, text):
    p = tmp_path / name; p.write_text(text, encoding="utf-8"); return p


def test_cpl_kicad_headers(tmp_path):
    p = _write(tmp_path, "kicad.csv", "Ref,PosX,PosY,Side,Rot\nU4,34.0,26.3,top,90\nR12,11.0,37.7,bottom,180\n")
    rows = ingest_cpl_csv(p, "SENSOR-NODE-V2")
    assert rows[0] == {"board_id": "SENSOR-NODE-V2", "designator": "U4", "x_mm": 34.0,
                       "y_mm": 26.3, "layer": "top", "rotation_deg": 90.0}
    assert rows[1]["layer"] == "bottom"


def test_cpl_altium_mm_and_jlcpcb_inch(tmp_path):
    p = _write(tmp_path, "altium.csv", 'Designator,"Center-X(mm)","Center-Y(mm)",Layer,Rotation\nR12,11.0 mm,37.7mm,Top,0\n')
    assert ingest_cpl_csv(p, "B")[0]["x_mm"] == 11.0
    p2 = _write(tmp_path, "jlc.csv", "Designator,Mid X,Mid Y,Layer,Rotation\nU4,1.34 in,1.04 in,Top,0\n")
    rows = ingest_cpl_csv(p2, "B")
    assert rows[0]["x_mm"] == pytest.approx(34.036, abs=0.01)
    with pytest.raises(ValueError):
        ingest_cpl_csv(_write(tmp_path, "bad.csv", "A,B\n1,2\n"), "B")


# --- Spatial mapper: px->mm, radius cutoff, OCR reconciliation ---
GEOM = BoardGeometry(board_id="SENSOR-NODE-V2", image_width_px=640, image_height_px=640,
                     board_width_mm=50.0, board_height_mm=50.0)
PLACEMENTS = [ComponentPlacement(board_id="SENSOR-NODE-V2", designator="U4", x_mm=33.9, y_mm=26.3),
              ComponentPlacement(board_id="SENSOR-NODE-V2", designator="R12", x_mm=10.9, y_mm=37.7),
              ComponentPlacement(board_id="SENSOR-NODE-V2", designator="C22", x_mm=16.8, y_mm=33.2)]
U4_BBOX = [412, 288, 455, 320]      # centre -> (33.9, 26.25) mm approx
R12_BBOX = [120, 140, 160, 175]     # centre -> (10.9, 37.7) mm approx


def mapper():
    return SpatialBOMMapper(GEOM, PLACEMENTS, max_radius_mm=6.0)


def test_bbox_to_mm_bottom_left_origin():
    x_mm, y_mm = mapper().bbox_to_mm(U4_BBOX)
    assert abs(x_mm - 33.9) < 1.0 and abs(y_mm - 26.3) < 1.0  # Y flipped for bottom-left origin


def test_spatial_fallback_resolves_missing_ocr():
    d, src, xy, dist = mapper().enrich(det(bbox=R12_BBOX, defect_type="missing_component"))
    assert src == "spatial_cpl" and d.nearest_silkscreen == "R12" and dist <= 2.5


def test_out_of_radius_stays_unattributed():
    d, src, xy, dist = mapper().enrich(det(bbox=[10, 10, 40, 40], defect_type="hairline_scratch"))
    assert src == "none" and d.nearest_silkscreen is None


def test_ocr_cpl_agree_and_conflicts():
    d, src, _, _ = mapper().enrich(det(nearest_silkscreen="U4"))
    assert src == "ocr_and_cpl" and d.nearest_silkscreen == "U4"
    # conflict, CPL very close (<=2.5mm) -> trust spatial
    d, src, _, dist = mapper().enrich(det(bbox=U4_BBOX, nearest_silkscreen="R12"))
    assert src == "ocr_cpl_conflict" and d.nearest_silkscreen == "U4" and dist <= 2.5
    # conflict, CPL hit 3-6mm away -> keep OCR, still flag conflict
    d, src, _, dist = mapper().enrich(det(bbox=[251, 200, 281, 230], nearest_silkscreen="U4"))
    assert src == "ocr_cpl_conflict" and d.nearest_silkscreen == "U4" and 2.5 < dist <= 6.0
