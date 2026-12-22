"""Data contracts: DefectDetection (in) -> DiagnosisReport (out). See docs/04_API_Spec.md."""
import math
import re
from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator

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


def _normalize_board_id(v: str) -> str:
    """Board IDs are codes: strip + upper-case so 'sensor-node-v2' matches KB 'SENSOR-NODE-V2'."""
    v = str(v).strip().upper()
    if not v:
        raise ValueError("board_id must not be empty")
    return v


_SILKSCREEN_RE = re.compile(r"^[A-Z]{1,3}[0-9]{1,4}[A-Z]?$")


class DefectDetection(BaseModel):
    board_id: str = Field(..., examples=["SENSOR-NODE-V2"])
    defect_type: DefectType = Field(..., description="canonical IPC defect family (retriever key)")
    cv_class: str | None = Field(default=None, description="raw detector label, e.g. DeepPCB 'short'/'open'; preserved for per-class mAP")
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: list[int] = Field(..., min_length=4, max_length=4, description="[x1,y1,x2,y2] pixels")
    nearest_silkscreen: str | None = Field(default=None, description="OCR label e.g. U4, R12")
    severity: Severity | None = Field(default=None, description="classifier severity, if reported")
    frame_source: str = Field(default="phone_stream", max_length=128)
    image_id: str | None = Field(default=None, max_length=256)

    @field_validator("board_id")
    @classmethod
    def _board_id_normalized(cls, v: str) -> str:
        return _normalize_board_id(v)

    @field_validator("cv_class")
    @classmethod
    def _cv_class_normalized(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = str(v).strip().lower()
        return v or None

    @field_validator("nearest_silkscreen")
    @classmethod
    def _silkscreen_sanitized(cls, v: str | None) -> str | None:
        # OCR garbage/injection text (spaces, newlines, instructions) degrades to None
        # ("unknown designator") instead of flowing into retrieval keys / LLM prompts.
        if v is None:
            return None
        cleaned = re.sub(r"\s+", "", str(v)).upper()
        return cleaned if _SILKSCREEN_RE.match(cleaned) else None

    @field_validator("bbox")
    @classmethod
    def _bbox_must_be_ordered(cls, v: list[int]) -> list[int]:
        # Length is enforced by Field(min/max_length); ordering + non-negative origin are
        # the API contract (docs/04 §1: 0 <= x1 < x2, 0 <= y1 < y2) — a degenerate or
        # negative box would corrupt IoU/spatial math.
        if len(v) == 4 and (v[0] < 0 or v[1] < 0 or v[2] <= v[0] or v[3] <= v[1]):
            raise ValueError(f"bbox must satisfy 0<=x1<x2 and 0<=y1<y2, got {v}")
        return v


class Citation(BaseModel):
    source_id: str = Field(..., min_length=1)
    doc_type: str = Field(..., min_length=1)
    excerpt: str = Field(..., min_length=1)

    @field_validator("source_id", "doc_type", "excerpt")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        s = str(v).strip()
        if not s:
            raise ValueError("Citation fields must not be blank")
        return v


class DiagnosisReport(BaseModel):
    component_summary: str = Field(..., min_length=1)
    verdict: Verdict
    disposition: Disposition | None = Field(default=None, description="pass/rework/scrap, set by policy gate from verdict")
    ipc_reference: str = Field(..., min_length=1)
    root_cause_hypothesis: str = Field(..., min_length=1)
    rework_steps: list[str]
    line_alert: str | None = None
    citations: list[Citation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _disposition_and_steps_consistent(self) -> "DiagnosisReport":
        if self.disposition is not None and self.disposition != VERDICT_TO_DISPOSITION[self.verdict]:
            raise ValueError(
                f"disposition {self.disposition!r} inconsistent with verdict {self.verdict!r} "
                f"(expected {VERDICT_TO_DISPOSITION[self.verdict]!r}); gate derives it — do not set it")
        steps = [s.strip() for s in self.rework_steps if s and s.strip()]
        if not steps:  # never emit an actionable-looking verdict with zero guidance steps
            steps = ["Inspect under magnification and raise a ticket with board_id, bbox and crop image for senior engineer review."]
        self.rework_steps = steps
        return self


class KBDocument(BaseModel):
    id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    metadata: dict  # doc_type, board_id, defect_type, designator — all required

    @field_validator("id", "text")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not str(v).strip():
            raise ValueError("KBDocument id and text must not be blank")
        return v

    @model_validator(mode="after")
    def _metadata_normalized(self) -> "KBDocument":
        required = ("doc_type", "board_id", "defect_type", "designator")
        meta = dict(self.metadata or {})
        for k in required:
            if k not in meta or not str(meta[k]).strip():
                raise ValueError(f"KBDocument {self.id!r}: metadata.{k} is required and non-empty")
        meta["doc_type"] = str(meta["doc_type"]).strip().lower()
        meta["board_id"] = _normalize_board_id(str(meta["board_id"]))
        meta["defect_type"] = str(meta["defect_type"]).strip().lower()
        meta["designator"] = str(meta["designator"]).strip().upper()
        self.metadata = meta
        return self


# --- Factory-intelligence layer (board-level rollup over single-defect reports) ---
DesignatorSource = Literal["ocr", "spatial_cpl", "ocr_and_cpl", "ocr_cpl_conflict", "none"]
DISPOSITION_PRIORITY = {"scrap": 4, "hold": 3, "rework": 2, "pass": 1}


class ComponentPlacement(BaseModel):
    board_id: str
    designator: str = Field(..., min_length=1)
    x_mm: float = Field(..., ge=-10_000.0, le=10_000.0)
    y_mm: float = Field(..., ge=-10_000.0, le=10_000.0)
    layer: Literal["top", "bottom"] = "top"
    rotation_deg: float = 0.0
    footprint: str | None = None

    @field_validator("board_id")
    @classmethod
    def _board_id_normalized(cls, v: str) -> str:
        return _normalize_board_id(v)

    @field_validator("designator")
    @classmethod
    def _designator_normalized(cls, v: str) -> str:
        v = str(v).strip().upper()
        if not v:
            raise ValueError("designator must not be empty")
        return v

    @field_validator("rotation_deg")
    @classmethod
    def _rotation_normalized(cls, v: float) -> float:
        val = float(v)
        if not math.isfinite(val):
            raise ValueError(f"rotation_deg must be finite, got {v!r}")
        return val % 360.0


class BoardGeometry(BaseModel):
    """Maps aligned image pixels to physical PCB millimeters."""
    board_id: str
    image_width_px: int = Field(..., gt=0)
    image_height_px: int = Field(..., gt=0)
    board_width_mm: float = Field(..., gt=0, allow_inf_nan=False)
    board_height_mm: float = Field(..., gt=0, allow_inf_nan=False)
    board_roi_px: list[int] | None = None  # PCB outline ROI [x1,y1,x2,y2] in aligned image
    origin: Literal["bottom_left", "top_left"] = "bottom_left"  # KiCad/Gerber default

    @field_validator("board_id")
    @classmethod
    def _board_id_normalized(cls, v: str) -> str:
        return _normalize_board_id(v)

    @field_validator("board_roi_px")
    @classmethod
    def _roi_must_be_ordered(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return v
        if len(v) != 4 or v[0] < 0 or v[1] < 0 or v[2] <= v[0] or v[3] <= v[1]:
            raise ValueError(f"board_roi_px must be [x1,y1,x2,y2] with 0<=x1<x2, 0<=y1<y2, got {v}")
        return v

    @model_validator(mode="after")
    def _roi_within_image(self) -> "BoardGeometry":
        if self.board_roi_px is not None:
            if self.board_roi_px[2] > self.image_width_px or self.board_roi_px[3] > self.image_height_px:
                raise ValueError(
                    f"board_roi_px {self.board_roi_px} exceeds image size "
                    f"{self.image_width_px}x{self.image_height_px}")
        return self


class DefectFinding(BaseModel):
    detection: DefectDetection
    report: DiagnosisReport
    designator_source: DesignatorSource = "none"
    board_xy_mm: tuple[float, float] | None = None
    nearest_cpl_dist_mm: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    deduped_count: int = Field(default=1, ge=1)  # >1 if overlapping crops merged via NMS


class SPCAlert(BaseModel):
    board_id: str
    designator: str
    defect_type: DefectType
    occurrences: int = Field(..., ge=0)
    window_boards: int = Field(..., ge=0)
    window_minutes: int = Field(..., ge=0)
    message: str = Field(..., min_length=1)

    @field_validator("board_id")
    @classmethod
    def _board_id_normalized(cls, v: str) -> str:
        return _normalize_board_id(v)


class BoardDiagnosisReport(BaseModel):
    inspection_id: str = Field(..., min_length=1)
    board_id: str
    board_serial: str | None = None
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    board_disposition: Disposition
    findings: list[DefectFinding] = Field(default_factory=list)
    ordered_rework_plan: list[str] = Field(default_factory=list)
    spc_alerts: list[SPCAlert] = Field(default_factory=list)
    stats: dict = Field(default_factory=dict)  # raw_count, after_nms, rag_calls, latency_ms

    @field_validator("board_id")
    @classmethod
    def _board_id_normalized(cls, v: str) -> str:
        return _normalize_board_id(v)

    @model_validator(mode="after")
    def _disposition_matches_findings(self) -> "BoardDiagnosisReport":
        if self.findings:
            expected = max(
                (f.report.disposition or VERDICT_TO_DISPOSITION[f.report.verdict] for f in self.findings),
                key=lambda d: DISPOSITION_PRIORITY.get(d, 3))
            if self.board_disposition != expected:
                raise ValueError(
                    f"board_disposition {self.board_disposition!r} inconsistent with findings "
                    f"(worst-case is {expected!r})")
        elif self.board_disposition != "pass":
            raise ValueError("board with no findings must have board_disposition='pass'")
        return self


class CorrectionRecord(BaseModel):
    correction_id: str = Field(..., min_length=1)
    report_id: str = Field(..., min_length=1)
    board_id: str
    defect_type: DefectType
    designator: str = "ANY"
    verdict_override: Verdict
    note: str
    inspector: str
    approved: bool
    rejection_reason: str | None = None
    created_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @field_validator("board_id")
    @classmethod
    def _board_id_normalized(cls, v: str) -> str:
        return _normalize_board_id(v)

    @field_validator("designator")
    @classmethod
    def _designator_normalized(cls, v: str) -> str:
        return str(v or "ANY").strip().upper() or "ANY"
