"""Corrections ledger: inspector feedback, linted at write time, synced to KB.

Enforces the engine authority hierarchy (IPC-A-610 > BOM > Corrections > Logs)
at the point of entry: safety-critical families can never be downgraded to
"acceptable" by a learned rule, and waiver language ("ship as-is") is rejected
deterministically. Only approved corrections enter the knowledge base, as
doc_type="correction" chunks the retriever already fetches. Stdlib only.
"""
import re, sqlite3, uuid
from pathlib import Path
try:
    from schemas import CorrectionRecord, DefectType, Verdict
except ImportError:
    from .schemas import CorrectionRecord, DefectType, Verdict

NON_WAIVABLE_DEFECTS = {"solder_bridge", "missing_component"}
UNSAFE_WAIVER_PATTERNS = re.compile(
    r"(ignore\s+ipc|override\s+ipc|ship\s+as[- ]?is|short\s+is\s+(fine|ok)|"
    r"bridge\s+is\s+(fine|ok)|exposed\s+copper\s+is\s+(fine|ok))", re.IGNORECASE)


def lint_correction(defect_type: DefectType, verdict_override: Verdict, note: str) -> tuple[bool, str | None]:
    """Deterministic IPC-A-610 safety linter run before persisting any learned rule."""
    if verdict_override == "ACCEPTABLE_WITH_MONITORING" and defect_type in NON_WAIVABLE_DEFECTS:
        return False, (f"IPC-A-610 guardrail: cannot downgrade {defect_type} to "
                       "ACCEPTABLE_WITH_MONITORING via a correction rule.")
    if UNSAFE_WAIVER_PATTERNS.search(note):
        return False, "IPC-A-610 guardrail: correction note attempts to waive a safety/clearance rule."
    if len(note.strip()) < 15:
        return False, "Correction note too brief — provide verifiable technical rationale."
    return True, None


class CorrectionsLedger:
    """Persists inspector corrections to SQLite + JSONL and syncs approved rules to the KB."""

    def __init__(self, indexer, db_path: str | Path = ":memory:",
                 jsonl_path: str | Path | None = None):
        self.indexer = indexer
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS corrections (
                correction_id TEXT PRIMARY KEY, report_id TEXT NOT NULL,
                board_id TEXT NOT NULL, defect_type TEXT NOT NULL,
                designator TEXT NOT NULL, verdict_override TEXT NOT NULL,
                note TEXT NOT NULL, inspector TEXT NOT NULL,
                approved INTEGER NOT NULL, rejection_reason TEXT,
                created_utc TEXT NOT NULL)""")
        self.conn.commit()

    def record_correction(self, *, report_id: str, board_id: str, defect_type: DefectType,
                          verdict_override: Verdict, note: str, inspector: str,
                          designator: str = "ANY") -> CorrectionRecord:
        ok, reason = lint_correction(defect_type, verdict_override, note)
        rec = CorrectionRecord(
            correction_id=f"CORR-{board_id}-{uuid.uuid4().hex[:6].upper()}",
            report_id=report_id, board_id=board_id, defect_type=defect_type,
            designator=designator.upper().strip() or "ANY",
            verdict_override=verdict_override, note=note.strip(),
            inspector=inspector, approved=ok, rejection_reason=reason)
        self.conn.execute(
            "INSERT INTO corrections VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (rec.correction_id, rec.report_id, rec.board_id, rec.defect_type,
             rec.designator, rec.verdict_override, rec.note, rec.inspector,
             int(rec.approved), rec.rejection_reason, rec.created_utc))
        self.conn.commit()
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(rec.model_dump_json() + "\n")
        if rec.approved and self.indexer is not None:
            self.indexer.ingest_documents([{
                "id": rec.correction_id,
                "text": (f"Inspector-learned correction ({rec.inspector}, ref {rec.report_id}, "
                         f"suggested {rec.verdict_override}): {rec.note}"),
                "metadata": {"doc_type": "correction", "board_id": rec.board_id,
                             "defect_type": rec.defect_type, "designator": rec.designator}}])
        return rec
