"""Multi-facet retrieval: 4 filtered lookups per detection (docs/06_RAG_Design.md).
Facets are keyed by the canonical IPC family (detection.defect_type), whatever the
raw cv_class was — so retrieval always finds an IPC rule (docs/10 taxonomy)."""
import logging

try:
    from schemas import DefectDetection
except ImportError:
    from .schemas import DefectDetection

logger = logging.getLogger(__name__)


class PCBContextRetriever:
    def __init__(self, collection): self.collection = collection

    def _query_facet(self, query_text, where_filter, n_results=2):
        try:
            res = self.collection.query(query_texts=[query_text], n_results=n_results, where=where_filter)
            if not isinstance(res, dict):
                raise TypeError(f"collection.query returned {type(res).__name__}, expected dict")
            ids = (res.get("ids") or [[]])[0] or []
            docs = (res.get("documents") or [[]])[0] or []
            metas = (res.get("metadatas") or [[]])[0] or []
            n = min(len(ids), len(docs), len(metas))  # tolerate ragged backend responses
            return [{"id": i, "text": t, "metadata": m or {}}
                    for i, t, m in zip(ids[:n], docs[:n], metas[:n])]
        except Exception as e:
            # Missing facet => empty per NFR-08, but never silently: a broken backend
            # must be visible in logs, not mistaken for "no records found".
            logger.warning("retrieval facet query failed (where=%r): %s: %s",
                           where_filter, type(e).__name__, e)
            return []

    def retrieve(self, detection: DefectDetection) -> dict[str, list[dict]]:
        des = (detection.nearest_silkscreen or "").upper().strip()
        board_id = str(detection.board_id or "").strip().upper()
        # Logs/corrections are scoped to this designator (or board-wide "ANY" rules):
        # a U4 correction must never be retrieved for an R12 defect.
        scoped = lambda doc_type: (
            {"$and": [{"doc_type": doc_type}, {"board_id": board_id},
                      {"defect_type": detection.defect_type},
                      {"$or": [{"designator": des}, {"designator": "ANY"}]}]}
            if des else
            {"$and": [{"doc_type": doc_type}, {"board_id": board_id},
                      {"defect_type": detection.defect_type},
                      *([{"designator": "ANY"}] if doc_type == "correction" else [])]})
        bom_filter = {"$and": [{"doc_type": "bom"}, {"board_id": board_id}]}
        if des: bom_filter["$and"].append({"designator": des})
        return {
            # No designator -> no guessed component. Engine must say "not found in BOM".
            "bom": self._query_facet(f"Component {des} function pins electrical specs", bom_filter) if des else [],
            "ipc_rules": self._query_facet(
                f"IPC-A-610 acceptance criteria for {detection.defect_type}",
                {"$and": [{"doc_type": "ipc_rule"}, {"defect_type": detection.defect_type}]}),
            "repair_logs": self._query_facet(
                f"{detection.defect_type} near {des} root cause rework fix",
                scoped("repair_log")),
            # Inspector corrections ledger (SolderSight pattern). Authority BELOW bom/ipc
            # in engine hierarchy — may refine, never override IPC clearance/safety.
            "corrections": self._query_facet(
                f"learned correction rule {detection.defect_type} near {des}",
                scoped("correction")),
        }
