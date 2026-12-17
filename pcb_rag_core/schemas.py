"""Data contracts: DefectDetection (in) -> DiagnosisReport (out). See docs/05_API_Spec.md."""
from typing import Literal
from pydantic import BaseModel, Field

DefectType = Literal["solder_bridge", "missing_component", "hairline_scratch"]
Verdict = Literal["REJECT", "REWORK_REQUIRED", "ACCEPTABLE_WITH_MONITORING"]
DocType = Literal["bom", "ipc_rule", "repair_log", "datasheet"]


class DefectDetection(BaseModel):
    board_id: str = Field(..., examples=["SENSOR-NODE-V2"])
    defect_type: DefectType
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: list[int] = Field(..., min_length=4, max_length=4, description="[x1,y1,x2,y2] pixels")
    nearest_silkscreen: str | None = Field(default=None, description="OCR label e.g. U4, R12")
    frame_source: str = Field(default="phone_stream")
    image_id: str | None = None


class Citation(BaseModel):
    source_id: str
    doc_type: str
    excerpt: str


class DiagnosisReport(BaseModel):
    component_summary: str
    verdict: Verdict
    ipc_reference: str
    root_cause_hypothesis: str
    rework_steps: list[str]
    line_alert: str | None = None
    citations: list[Citation] = Field(default_factory=list)


class KBDocument(BaseModel):
    id: str
    text: str
    metadata: dict  # doc_type, board_id, defect_type, designator
