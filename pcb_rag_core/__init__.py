"""Core RAG component — vision/phone layer plugs in via DefectDetection -> DiagnosisReport."""
try:
    from schemas import Citation, DefectDetection, DiagnosisReport
    from indexer import PCBKnowledgeIndexer
    from retriever import PCBContextRetriever
    from engine import PCBRagEngine, apply_policy_gate
    from vision_adapter import Region, changed_regions, detections_from_regions, grid_regions
except ImportError:  # package-style import
    from .schemas import Citation, DefectDetection, DiagnosisReport
    from .indexer import PCBKnowledgeIndexer
    from .retriever import PCBContextRetriever
    from .engine import PCBRagEngine, apply_policy_gate
    from .vision_adapter import Region, changed_regions, detections_from_regions, grid_regions

__all__ = ["DefectDetection", "DiagnosisReport", "Citation",
           "PCBKnowledgeIndexer", "PCBContextRetriever", "PCBRagEngine", "apply_policy_gate",
           "Region", "changed_regions", "grid_regions", "detections_from_regions"]
