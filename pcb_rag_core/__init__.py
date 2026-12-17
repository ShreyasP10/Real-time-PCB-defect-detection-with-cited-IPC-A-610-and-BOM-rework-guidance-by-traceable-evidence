"""Core RAG component — vision/phone layer plugs in via DefectDetection -> DiagnosisReport."""
try:
    from schemas import Citation, DefectDetection, DiagnosisReport
    from indexer import PCBKnowledgeIndexer
    from retriever import PCBContextRetriever
    from engine import PCBRagEngine
except ImportError:  # package-style import
    from .schemas import Citation, DefectDetection, DiagnosisReport
    from .indexer import PCBKnowledgeIndexer
    from .retriever import PCBContextRetriever
    from .engine import PCBRagEngine

__all__ = ["DefectDetection", "DiagnosisReport", "Citation",
           "PCBKnowledgeIndexer", "PCBContextRetriever", "PCBRagEngine"]
