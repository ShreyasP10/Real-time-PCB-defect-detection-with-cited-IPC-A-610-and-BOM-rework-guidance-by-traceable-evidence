"""Multi-facet retrieval: 4 filtered lookups per detection (docs/06_RAG_Design.md).
Facets are keyed by the canonical IPC family (detection.defect_type), whatever the
raw cv_class was — so retrieval always finds an IPC rule (docs/10 taxonomy)."""
try:
    from schemas import DefectDetection
except ImportError:
    from .schemas import DefectDetection


class PCBContextRetriever:
    def __init__(self, collection): self.collection = collection

    def _query_facet(self, query_text, where_filter, n_results=2):
        try:
            res = self.collection.query(query_texts=[query_text], n_results=n_results, where=where_filter)
        except Exception:
            return []
        if not res.get("ids") or not res["ids"][0]: return []
        return [{"id": i, "text": t, "metadata": m}
                for i, t, m in zip(res["ids"][0], res["documents"][0], res["metadatas"][0])]

    def retrieve(self, detection: DefectDetection) -> dict[str, list[dict]]:
        des = (detection.nearest_silkscreen or "").upper().strip()
        bom_filter = {"$and": [{"doc_type": "bom"}, {"board_id": detection.board_id}]}
        if des: bom_filter["$and"].append({"designator": des})
        return {
            # No designator -> no guessed component. Engine must say "not found in BOM".
            "bom": self._query_facet(f"Component {des} function pins electrical specs", bom_filter) if des else [],
            "ipc_rules": self._query_facet(
                f"IPC-A-610 acceptance criteria for {detection.defect_type}",
                {"$and": [{"doc_type": "ipc_rule"}, {"defect_type": detection.defect_type}]}),
            "repair_logs": self._query_facet(
                f"{detection.defect_type} near {des} root cause rework fix",
                {"$and": [{"doc_type": "repair_log"}, {"board_id": detection.board_id},
                          {"defect_type": detection.defect_type}]}),
            # Inspector corrections ledger (SolderSight pattern). Authority BELOW bom/ipc
            # in engine hierarchy — may refine, never override IPC clearance/safety.
            "corrections": self._query_facet(
                f"learned correction rule {detection.defect_type} near {des}",
                {"$and": [{"doc_type": "correction"}, {"board_id": detection.board_id},
                          {"defect_type": detection.defect_type}]}),
        }
