"""Core RAG component — vision/phone layer plugs in via DefectDetection -> DiagnosisReport."""
try:
    from schemas import Citation, DefectDetection, DiagnosisReport
    from indexer import PCBKnowledgeIndexer
    from retriever import PCBContextRetriever
    from engine import PCBRagEngine, apply_policy_gate
    from ingest import docs_from_bom_csv, docs_from_file, docs_from_pdf, docs_from_text
    from vision_adapter import (Region, align_to_template, changed_regions,
                                detections_from_regions, grid_regions)
except ImportError:  # package-style import
    from .schemas import Citation, DefectDetection, DiagnosisReport
    from .indexer import PCBKnowledgeIndexer
    from .retriever import PCBContextRetriever
    from .engine import PCBRagEngine, apply_policy_gate
    from .ingest import docs_from_bom_csv, docs_from_file, docs_from_pdf, docs_from_text
    from .vision_adapter import (Region, align_to_template, changed_regions,
                                 detections_from_regions, grid_regions)

__all__ = ["DefectDetection", "DiagnosisReport", "Citation",
           "PCBKnowledgeIndexer", "PCBContextRetriever", "PCBRagEngine", "apply_policy_gate",
           "Region", "changed_regions", "grid_regions", "detections_from_regions",
           "align_to_template", "docs_from_bom_csv", "docs_from_text",
           "docs_from_pdf", "docs_from_file"]
