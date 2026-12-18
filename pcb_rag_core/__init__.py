"""Core RAG component — vision/phone layer plugs in via DefectDetection -> DiagnosisReport.
Factory layer: BoardInspector (triage) over SpatialBOMMapper + SPCTracker +
CorrectionsLedger; single-defect engine.diagnose() contract unchanged."""
try:
    from schemas import (BoardDiagnosisReport, BoardGeometry, ComponentPlacement,
                         CorrectionRecord, DefectDetection, DefectFinding,
                         DiagnosisReport, SPCAlert, Citation)
    from corrections import CorrectionsLedger, lint_correction
    from engine import PCBRagEngine, apply_policy_gate, verify_citations
    from image_input import CropLabel, YoloCropClassifier, detections_from_image, inspect_image
    from indexer import PCBKnowledgeIndexer
    from ingest import docs_from_bom_csv, docs_from_file, docs_from_pdf, docs_from_text, ingest_cpl_csv
    from retriever import PCBContextRetriever
    from spc import SPCTracker
    from spatial_bom import SpatialBOMMapper
    from triage import BoardInspector, bbox_iou, nms_detections
    from vision_adapter import (Region, align_to_template, changed_regions,
                                detections_from_regions, grid_regions)
except ImportError:  # package-style import
    from .schemas import (BoardDiagnosisReport, BoardGeometry, ComponentPlacement,
                          CorrectionRecord, DefectDetection, DefectFinding,
                          DiagnosisReport, SPCAlert, Citation)
    from .corrections import CorrectionsLedger, lint_correction
    from .engine import PCBRagEngine, apply_policy_gate, verify_citations
    from .image_input import CropLabel, YoloCropClassifier, detections_from_image, inspect_image
    from .indexer import PCBKnowledgeIndexer
    from .ingest import docs_from_bom_csv, docs_from_file, docs_from_pdf, docs_from_text, ingest_cpl_csv
    from .retriever import PCBContextRetriever
    from .spc import SPCTracker
    from .spatial_bom import SpatialBOMMapper
    from .triage import BoardInspector, bbox_iou, nms_detections
    from .vision_adapter import (Region, align_to_template, changed_regions,
                                 detections_from_regions, grid_regions)

__all__ = ["DefectDetection", "DiagnosisReport", "Citation",
           "BoardDiagnosisReport", "BoardGeometry", "ComponentPlacement",
           "CorrectionRecord", "DefectFinding", "SPCAlert",
           "PCBKnowledgeIndexer", "PCBContextRetriever", "PCBRagEngine", "apply_policy_gate", "verify_citations",
           "Region", "changed_regions", "grid_regions", "detections_from_regions",
           "align_to_template", "CropLabel", "YoloCropClassifier",
           "detections_from_image", "inspect_image",
           "docs_from_bom_csv", "docs_from_text",
           "docs_from_pdf", "docs_from_file", "ingest_cpl_csv",
           "SpatialBOMMapper", "BoardInspector", "bbox_iou", "nms_detections",
           "SPCTracker", "CorrectionsLedger", "lint_correction"]
