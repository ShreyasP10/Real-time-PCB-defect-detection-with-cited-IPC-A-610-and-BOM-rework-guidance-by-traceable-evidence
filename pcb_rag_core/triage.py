"""Board triage orchestrator: many detections -> one board-level diagnosis.

Pipeline per board: IoU NMS dedup -> spatial BOM enrichment -> within-board
RAG cache -> per-defect PCBRagEngine.diagnose() -> worst-case disposition
rollup (scrap > hold > rework > pass) -> safe-ordered rework plan -> SPC log.
Single-defect contract (engine.diagnose) is unchanged.
"""
import time, uuid
try:
    from schemas import (DISPOSITION_PRIORITY, BoardDiagnosisReport, DefectDetection,
                         DefectFinding)
except ImportError:
    from .schemas import (DISPOSITION_PRIORITY, BoardDiagnosisReport, DefectDetection,
                          DefectFinding)

# Safe bench order: clear shorts before reflowing/powering, check opens, replace parts, cosmetic last
REWORK_STAGE_ORDER = {"solder_bridge": 1, "hairline_scratch": 2, "missing_component": 3}


def bbox_iou(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def nms_detections(detections: list[DefectDetection], iou_threshold: float = 0.45
                   ) -> list[tuple[DefectDetection, int]]:
    """Class-aware IoU NMS returning [(kept_detection, merged_count), ...]."""
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[tuple[DefectDetection, int]] = []
    for det in ordered:
        merged = False
        for idx, (k_det, count) in enumerate(kept):
            if k_det.defect_type == det.defect_type and bbox_iou(k_det.bbox, det.bbox) >= iou_threshold:
                kept[idx] = (k_det, count + 1)
                merged = True
                break
        if not merged:
            kept.append((det, 1))
    return kept


class BoardInspector:
    """Orchestrates spatial mapping, NMS, RAG diagnosis, SPC logging, and board rollup."""

    def __init__(self, engine, spatial_mappers: dict | None = None, spc_tracker=None,
                 iou_threshold: float = 0.45):
        self.engine = engine
        self.spatial_mappers = spatial_mappers or {}  # board_id -> SpatialBOMMapper
        self.spc_tracker = spc_tracker
        self.iou_threshold = iou_threshold

    def inspect_board(self, board_id: str, detections: list[DefectDetection],
                      board_serial: str | None = None, layer: str = "top") -> BoardDiagnosisReport:
        t0 = time.perf_counter()
        inspection_id = f"INSP-{uuid.uuid4().hex[:10].upper()}"
        nms_items = nms_detections(detections, iou_threshold=self.iou_threshold)
        mapper = self.spatial_mappers.get(board_id)
        rag_cache: dict[tuple, object] = {}
        findings: list[DefectFinding] = []
        rag_calls = 0
        for det, count in nms_items:
            if mapper is not None:
                det, src, xy_mm, dist_mm = mapper.enrich(det, layer=layer)
            else:
                src = "ocr" if det.nearest_silkscreen else "none"
                xy_mm, dist_mm = None, None
            # Bucket confidence by the policy-gate boundary (<0.5 vs >=0.5): gate behaviour stays exact.
            cache_key = (det.board_id, det.defect_type, det.cv_class,
                         det.nearest_silkscreen, det.severity, det.confidence >= 0.5)
            if cache_key in rag_cache:
                rep = rag_cache[cache_key].model_copy(deep=True)
            else:
                rep = self.engine.diagnose(det)
                rag_cache[cache_key] = rep
                rag_calls += 1
            if src == "ocr_cpl_conflict":
                note = f"Spatial cross-check warning: OCR and CPL disagreed near {xy_mm} mm."
                rep.line_alert = f"{rep.line_alert} {note}" if rep.line_alert else note
            findings.append(DefectFinding(
                detection=det, report=rep, designator_source=src,
                board_xy_mm=xy_mm, nearest_cpl_dist_mm=dist_mm, deduped_count=count))
        board_disp = "pass" if not findings else max(
            (f.report.disposition or "hold" for f in findings),
            key=lambda d: DISPOSITION_PRIORITY[d])
        ordered_steps: list[str] = []
        for f in sorted(findings, key=lambda x: (
                REWORK_STAGE_ORDER.get(x.detection.defect_type, 99),
                x.detection.nearest_silkscreen or "ZZZ")):
            if f.report.disposition in {"rework", "hold"}:
                tag = f"[{f.detection.defect_type} @ {f.detection.nearest_silkscreen or 'UNKNOWN'}]"
                ordered_steps.extend(f"{tag} {step}" for step in f.report.rework_steps)
        spc_alerts = []
        if self.spc_tracker is not None:
            spc_alerts = self.spc_tracker.record_and_check(
                inspection_id=inspection_id, board_id=board_id,
                board_serial=board_serial, findings=findings)
        return BoardDiagnosisReport(
            inspection_id=inspection_id, board_id=board_id, board_serial=board_serial,
            board_disposition=board_disp, findings=findings,
            ordered_rework_plan=ordered_steps, spc_alerts=spc_alerts,
            stats={"raw_detections": len(detections), "after_nms": len(nms_items),
                   "rag_calls": rag_calls,
                   "latency_ms": round((time.perf_counter() - t0) * 1000, 2)})
