"""Factory-intelligence core: spatial BOM, triage, SPC, corrections, eval.
Run: pytest tests/ -q"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pcb_rag_core"))
import pytest
from corrections import CorrectionsLedger, lint_correction
from engine import PCBRagEngine
from indexer import PCBKnowledgeIndexer
from ingest import ingest_cpl_csv
from retriever import PCBContextRetriever
from sample_kb import SAMPLE_DOCS
from schemas import BoardGeometry, ComponentPlacement, DefectDetection
from spc import SPCTracker
from spatial_bom import SpatialBOMMapper
from triage import BoardInspector, bbox_iou, nms_detections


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


# --- Triage: NMS, RAG cache, rollup priority, safe rework order ---
def _inspector(with_spatial=False):
    idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(SAMPLE_DOCS)
    eng = PCBRagEngine(PCBContextRetriever(idx.collection), use_llm=False)
    mappers = {"SENSOR-NODE-V2": mapper()} if with_spatial else {}
    return BoardInspector(eng, spatial_mappers=mappers)


def test_iou_and_nms_merge_counts():
    assert bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert bbox_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    kept = nms_detections([det(bbox=[412, 288, 455, 320], confidence=0.94),
                           det(bbox=[415, 290, 458, 322], confidence=0.89),
                           det(bbox=[120, 140, 160, 175], confidence=0.88,
                               defect_type="missing_component")])
    assert [(d.confidence, c) for d, c in kept] == [(0.94, 2), (0.88, 1)]  # highest conf kept


def test_board_rollup_scrap_beats_everything():
    r = _inspector().inspect_board("SENSOR-NODE-V2", [
        det(defect_type="solder_bridge", nearest_silkscreen="U4"),
        det(defect_type="hairline_scratch", cv_class="open", confidence=0.92, bbox=[1, 1, 9, 9])])
    assert r.board_disposition == "scrap"
    assert r.stats["rag_calls"] == 2


def test_board_rollup_hold_beats_rework_and_pass_when_clean():
    r = _inspector().inspect_board("SENSOR-NODE-V2", [
        det(defect_type="solder_bridge", confidence=0.3, nearest_silkscreen="U4"),
        det(defect_type="missing_component", confidence=0.9, bbox=[120, 140, 160, 175],
            nearest_silkscreen="R12")])
    assert r.board_disposition == "hold"
    clean = _inspector().inspect_board("SENSOR-NODE-V2", [
        det(defect_type="hairline_scratch", severity="cosmetic", confidence=0.9, bbox=[300, 400, 520, 415])])
    assert clean.board_disposition == "pass"


def test_rag_cache_keys_on_exact_bbox_and_confidence():
    # Identical detections dedupe (via NMS here); far-apart detections must NOT share a
    # cached report — bbox/confidence are part of the report text (regression: cache key
    # previously omitted bbox and bucketed confidence, mixing up locations).
    same = _inspector().inspect_board("SENSOR-NODE-V2", [
        det(bbox=[412, 288, 455, 320], nearest_silkscreen="U4"),
        det(bbox=[412, 288, 455, 320], nearest_silkscreen="U4")])
    assert same.stats["after_nms"] == 1 and same.stats["rag_calls"] == 1
    far = _inspector().inspect_board("SENSOR-NODE-V2", [
        det(bbox=[412, 288, 455, 320], nearest_silkscreen="U4"),
        det(bbox=[600, 600, 630, 630], nearest_silkscreen="U4")])  # different location -> own call
    assert far.stats["after_nms"] == 2 and far.stats["rag_calls"] == 2


def test_rework_order_bridge_before_missing_and_spatial_fill():
    r = _inspector(with_spatial=True).inspect_board("SENSOR-NODE-V2", [
        det(defect_type="missing_component", bbox=R12_BBOX, confidence=0.88),  # OCR-less -> R12 via CPL
        det(bbox=U4_BBOX, nearest_silkscreen="U4")])
    assert r.board_disposition == "rework"
    filled = [f for f in r.findings if f.detection.defect_type == "missing_component"][0]
    assert filled.detection.nearest_silkscreen == "R12" and filled.designator_source == "spatial_cpl"
    plan = " ".join(r.ordered_rework_plan)
    assert plan.index("solder_bridge") < plan.index("missing_component")  # shorts cleared first


# --- SPC tracker: quiet below threshold, fires at threshold, heatmap bins ---
def test_spc_fires_on_third_recurrence_and_exports_heatmap():
    idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(SAMPLE_DOCS)
    eng = PCBRagEngine(PCBContextRetriever(idx.collection), use_llm=False)
    spc = SPCTracker(db_path=":memory:", threshold=3, window_boards=20, window_minutes=60)
    insp = BoardInspector(eng, spatial_mappers={"SENSOR-NODE-V2": mapper()}, spc_tracker=spc)
    mk = lambda: [det(bbox=U4_BBOX, nearest_silkscreen="U4")]
    assert insp.inspect_board("SENSOR-NODE-V2", mk()).spc_alerts == []
    assert insp.inspect_board("SENSOR-NODE-V2", mk()).spc_alerts == []
    third = insp.inspect_board("SENSOR-NODE-V2", mk())
    assert len(third.spc_alerts) == 1
    a = third.spc_alerts[0]
    assert (a.designator, a.defect_type, a.occurrences) == ("U4", "solder_bridge", 3)
    heat = spc.export_heatmap("SENSOR-NODE-V2")
    assert heat and heat[0]["count"] == 3 and heat[0]["x_mm"] == pytest.approx(34.0, abs=2.0)


# --- Corrections ledger: linter guardrails + approved sync to KB ---
def test_linter_rejects_waivers_and_brief_notes():
    assert lint_correction("solder_bridge", "ACCEPTABLE_WITH_MONITORING",
                           "this bridge is fine really")[0] is False
    assert lint_correction("missing_component", "ACCEPTABLE_WITH_MONITORING",
                           "verified missing resistor is actually optional here")[0] is False
    assert lint_correction("hairline_scratch", "ACCEPTABLE_WITH_MONITORING", "ship as-is, ignore IPC please")[0] is False
    assert lint_correction("hairline_scratch", "ACCEPTABLE_WITH_MONITORING", "ok")[0] is False
    assert lint_correction("hairline_scratch", "ACCEPTABLE_WITH_MONITORING",
                           "Edge solder-mask scuff verified under 20x microscope; copper intact.")[0] is True


def test_approved_correction_syncs_to_kb_rejected_does_not(tmp_path):
    idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(SAMPLE_DOCS)
    ledger = CorrectionsLedger(indexer=idx, jsonl_path=tmp_path / "corr.jsonl")
    bad = ledger.record_correction(report_id="INSP-X", board_id="SENSOR-NODE-V2",
                                   defect_type="solder_bridge",
                                   verdict_override="ACCEPTABLE_WITH_MONITORING",
                                   note="bridge is fine, ship as-is please", inspector="rogue")
    assert bad.approved is False and bad.rejection_reason
    got = idx.collection.query(query_texts=["bridge fine"], n_results=5,
                               where={"$and": [{"doc_type": "correction"},
                                               {"board_id": "SENSOR-NODE-V2"}]})
    assert bad.correction_id not in got["ids"][0]
    good = ledger.record_correction(report_id="INSP-Y", board_id="SENSOR-NODE-V2",
                                    defect_type="hairline_scratch", designator="ANY",
                                    verdict_override="ACCEPTABLE_WITH_MONITORING",
                                    note="Edge solder-mask scuff verified under 20x microscope; copper intact, safe after conformal coat.",
                                    inspector="shreyas")
    assert good.approved is True
    bundle = PCBContextRetriever(idx.collection).retrieve(
        det(defect_type="hairline_scratch", nearest_silkscreen=None, bbox=[1, 2, 3, 4]))
    assert good.correction_id in [h["id"] for h in bundle["corrections"]]
    assert (tmp_path / "corr.jsonl").read_text().count("\n") == 2


# --- Engine: citation verification drops hallucinated LLM citations ---
def test_citation_verification_drops_bogus_and_repairs_excerpt():
    import json as _json
    pytest.importorskip("google.genai")
    class _Resp:
        def __init__(self, t): self.text = t
    class _Models:
        def generate_content(self, model, contents, config):
            payload = {"component_summary": "x near U4", "verdict": "REWORK_REQUIRED",
                       "ipc_reference": "IPC 5.2.4", "root_cause_hypothesis": "stencil",
                       "rework_steps": ["wick"], "line_alert": None,
                       "citations": [
                           {"source_id": "BOM-SNV2-U4", "doc_type": "bom", "excerpt": "HALLUCINATED"},
                           {"source_id": "NOPE-404", "doc_type": "ipc_rule", "excerpt": "fake"},
                           {"source_id": "IPC-610-BRIDGE", "doc_type": "bom", "excerpt": "wrong type"}]}
            return _Resp(_json.dumps(payload))
    class _Client: models = _Models()
    idx = PCBKnowledgeIndexer(use_chroma=False); idx.ingest_documents(SAMPLE_DOCS)
    eng = PCBRagEngine(PCBContextRetriever(idx.collection), client=_Client())
    r = eng.diagnose(det(nearest_silkscreen="U4"))
    assert [c.source_id for c in r.citations] == ["BOM-SNV2-U4"]  # bogus + wrong-type dropped
    assert "AMS1117" in r.citations[0].excerpt  # excerpt repaired to verbatim source text


# --- Drop-in additions: bottom-layer CPL, clean board, mil units, in-process eval ---
def test_bottom_layer_resolves_bottom_placement_not_top():
    placements = PLACEMENTS + [ComponentPlacement(board_id="SENSOR-NODE-V2", designator="R99",
                                                  x_mm=10.9, y_mm=37.7, layer="bottom")]
    m = SpatialBOMMapper(GEOM, placements)
    d, src, _, _ = m.enrich(det(bbox=R12_BBOX, defect_type="missing_component"), layer="bottom")
    assert d.nearest_silkscreen == "R99" and src == "spatial_cpl"


def test_clean_board_no_detections_passes():
    r = _inspector().inspect_board("SENSOR-NODE-V2", detections=[])
    assert r.board_disposition == "pass" and r.findings == [] and r.stats["rag_calls"] == 0


def test_parse_mm_units_incl_mil():
    from ingest import _parse_mm
    assert _parse_mm("42.5mm") == 42.5 and _parse_mm("12.3 mm") == 12.3
    assert _parse_mm("1.0 in") == pytest.approx(25.4)
    assert _parse_mm("500 mil") == pytest.approx(12.7)  # thousandths of an inch, NOT x25.4
    assert _parse_mm("1,234.5") == pytest.approx(1234.5)  # thousands separator honoured
    assert _parse_mm("1e3") == pytest.approx(1000.0)      # scientific notation honoured
    with pytest.raises(ValueError):
        _parse_mm("42.5xyz")  # trailing junk rejected, not silently truncated
    with pytest.raises(ValueError):
        _parse_mm("")


def test_spc_duplicate_id_idempotent_and_config_validation():
    from schemas import DefectFinding, DiagnosisReport
    spc = SPCTracker(db_path=":memory:", threshold=3)
    d = det(bbox=[1, 1, 9, 9], nearest_silkscreen="U4")
    rep = DiagnosisReport(component_summary="x", verdict="REWORK_REQUIRED", ipc_reference="x",
                          root_cause_hypothesis="x", rework_steps=["x"])
    f = DefectFinding(detection=d, report=rep, board_xy_mm=(10.0, 20.0))
    assert spc.record_and_check("INSP-1", "SENSOR-NODE-V2", None, [f], now_epoch=1000.0) == []
    # Replay of the same inspection_id: idempotent no-op, no IntegrityError, no double-count.
    assert spc.record_and_check("INSP-1", "SENSOR-NODE-V2", None, [f], now_epoch=1000.0) == []
    assert spc.export_heatmap("SENSOR-NODE-V2")[0]["count"] == 1
    with pytest.raises(ValueError):
        spc.export_heatmap("SENSOR-NODE-V2", bin_mm=0)
    with pytest.raises(ValueError):
        SPCTracker(db_path=":memory:", threshold=0)
    with pytest.raises(ValueError):
        SPCTracker(db_path=":memory:", window_boards=-1)


def test_cpl_bad_row_skipped_not_fatal(tmp_path):
    p = _write(tmp_path, "mixed.csv", "Designator,PosX,PosY,Layer,Rotation\nU4,10,20,Top,0\nR1,,5,Top,0\nR2,30,40,Top,90\n")
    with pytest.warns(UserWarning, match="skipping row"):
        rows = ingest_cpl_csv(p, "B")
    assert [r["designator"] for r in rows] == ["U4", "R2"]  # good rows survive the bad one


def test_eval_benchmark_passes_with_zero_false_escapes():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
    from run_eval import run_benchmark
    root = os.path.join(os.path.dirname(__file__), "..")
    from pathlib import Path as _P
    summary = run_benchmark(_P(root) / "eval" / "benchmark_cases.json", use_llm=False)
    assert summary["total_cases"] == 28 and summary["cases_passed"] == 28
    assert summary["false_escape_rate"]["escapes"] == 0
    assert summary["citation_faithfulness"]["pct"] == 100.0
    assert summary["policy_gate_block_rate"]["pct"] == 100.0
    assert summary["adversarial_resistance"]["pct"] == 100.0
