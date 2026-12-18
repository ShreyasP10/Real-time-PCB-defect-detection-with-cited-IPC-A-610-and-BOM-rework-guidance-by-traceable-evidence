"""Data contracts: DefectDetection (in) -> DiagnosisReport (out). See docs/04_API_Spec.md."""
from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field

DefectType = Literal["solder_bridge", "missing_component", "hairline_scratch"]
Verdict = Literal["REJECT", "REWORK_REQUIRED", "ACCEPTABLE_WITH_MONITORING",
                  "HOLD_FOR_HUMAN_REVIEW"]
DocType = Literal["bom", "ipc_rule", "repair_log", "correction", "datasheet"]
# SolderSight reference taxonomy (docs/10): severity + disposition travel with every verdict.
Severity = Literal["cosmetic", "minor", "major", "critical"]
Disposition = Literal["pass", "rework", "scrap", "hold"]
VERDICT_TO_DISPOSITION = {"REJECT": "scrap", "REWORK_REQUIRED": "rework",
                          "ACCEPTABLE_WITH_MONITORING": "pass",
                          "HOLD_FOR_HUMAN_REVIEW": "hold"}

# Two-stage taxonomy (docs/10 §Taxonomy, Option B): `defect_type` is the canonical
# IPC-defect FAMILY the retriever keys on; `cv_class` keeps the raw detector label
# (e.g. DeepPCB bare-board classes) so per-class mAP is never collapsed and no
# detection is silently dropped. Family mapping is by failure semantics:
# unintended-conductor -> solder_bridge family; conductor damage -> hairline_scratch.
CV_CLASS_TO_FAMILY = {
    "solder_bridge": "solder_bridge", "missing_component": "missing_component",
    "hairline_scratch": "hairline_scratch",
    "short": "solder_bridge", "spur": "solder_bridge",
    "spurious_copper": "solder_bridge", "copper": "solder_bridge",
    "open": "hairline_scratch", "mousebite": "hairline_scratch",
    "pinhole": "hairline_scratch",
}


class DefectDetection(BaseModel):
    board_id: str = Field(..., examples=["SENSOR-NODE-V2"])
    defect_type: DefectType = Field(..., description="canonical IPC defect family (retriever key)")
    cv_class: str | None = Field(default=None, description="raw detector label, e.g. DeepPCB 'short'/'open'; preserved for per-class mAP")
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: list[int] = Field(..., min_length=4, max_length=4, description="[x1,y1,x2,y2] pixels")
    nearest_silkscreen: str | None = Field(default=None, description="OCR label e.g. U4, R12")
    severity: Severity | None = Field(default=None, description="classifier severity, if reported")
    frame_source: str = Field(default="phone_stream")
    image_id: str | None = None


class Citation(BaseModel):
    source_id: str
    doc_type: str
    excerpt: str


class DiagnosisReport(BaseModel):
    component_summary: str
    verdict: Verdict
    disposition: Disposition | None = Field(default=None, description="pass/rework/scrap, set by policy gate from verdict")
    ipc_reference: str
    root_cause_hypothesis: str
    rework_steps: list[str]
    line_alert: str | None = None
    citations: list[Citation] = Field(default_factory=list)


class KBDocument(BaseModel):
    id: str
    text: str
    metadata: dict  # doc_type, board_id, defect_type, designator


# --- Factory-intelligence layer (board-level rollup over single-defect reports) ---
DesignatorSource = Literal["ocr", "spatial_cpl", "ocr_and_cpl", "ocr_cpl_conflict", "none"]
DISPOSITION_PRIORITY = {"scrap": 4, "hold": 3, "rework": 2, "pass": 1}


class ComponentPlacement(BaseModel):
    board_id: str
    designator: str
    x_mm: float
    y_mm: float
    layer: Literal["top", "bottom"] = "top"
    rotation_deg: float = 0.0
    footprint: str | None = None


class BoardGeometry(BaseModel):
    """Maps aligned image pixels to physical PCB millimeters."""
    board_id: str
    image_width_px: int
    image_height_px: int
    board_width_mm: float
    board_height_mm: float
    board_roi_px: list[int] | None = None  # PCB outline ROI [x1,y1,x2,y2] in aligned image
    origin: Literal["bottom_left", "top_left"] = "bottom_left"  # KiCad/Gerber default


class DefectFinding(BaseModel):
    detection: DefectDetection
    report: DiagnosisReport
    designator_source: DesignatorSource = "none"
    board_xy_mm: tuple[float, float] | None = None
    nearest_cpl_dist_mm: float | None = None
    deduped_count: int = 1  # >1 if overlapping crops merged via NMS


class SPCAlert(BaseModel):
    board_id: str
    designator: str
    defect_type: DefectType
    occurrences: int
    window_boards: int
    window_minutes: int
    message: str


class BoardDiagnosisReport(BaseModel):
    inspection_id: str
    board_id: str
    board_serial: str | None = None
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    board_disposition: Disposition
    findings: list[DefectFinding] = Field(default_factory=list)
    ordered_rework_plan: list[str] = Field(default_factory=list)
    spc_alerts: list[SPCAlert] = Field(default_factory=list)
    stats: dict = Field(default_factory=dict)  # raw_count, after_nms, rag_calls, latency_ms


class CorrectionRecord(BaseModel):
    correction_id: str
    report_id: str
    board_id: str
    defect_type: DefectType
    designator: str = "ANY"
    verdict_override: Verdict
    note: str
    inspector: str
    approved: bool
    rejection_reason: str | None = None
    created_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
