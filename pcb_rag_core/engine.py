"""Grounded synthesis. Gemini (structured JSON) if GEMINI_API_KEY set, else deterministic mock.

Mock mode = offline/demo/testing only. It still only uses retrieved text and attaches real citations,
so the contract is fully exercised without any API key. See docs/06_RAG_Design.md §5.
"""
import os, re
try:
    from schemas import VERDICT_TO_DISPOSITION, Citation, DefectDetection, DiagnosisReport
except ImportError:
    from .schemas import VERDICT_TO_DISPOSITION, Citation, DefectDetection, DiagnosisReport

# SolderSight policy-gate lesson (docs/10): the gate fails closed in BOTH directions —
# a shaky claim can neither ship a bad board (false escape) nor scrap a good one.
MIN_CONFIDENCE = 0.5


def apply_policy_gate(detection: DefectDetection, report: DiagnosisReport) -> DiagnosisReport:
    """Deterministic post-check on any (LLM or mock) report. Mutates+returns report.

    - disposition is always derived from verdict, never trusted from the LLM.
    - confidence < MIN_CONFIDENCE (incl. the [0.25, 0.50) band from a real template-diff
      delta): verdict -> HOLD_FOR_HUMAN_REVIEW, whatever was proposed. Never pass on doubt.
    - ACCEPTABLE_WITH_MONITORING additionally requires an ipc_rule citation; without one
      it escalates to REWORK_REQUIRED.
    """
    def _alert(note: str) -> None:
        report.line_alert = f"{report.line_alert} {note}" if report.line_alert else note

    if detection.confidence < MIN_CONFIDENCE:
        report.verdict = "HOLD_FOR_HUMAN_REVIEW"
        report.disposition = VERDICT_TO_DISPOSITION[report.verdict]
        _alert(f"Policy gate: confidence {detection.confidence:.2f} < {MIN_CONFIDENCE} — "
               "held for human review (fail-closed; never pass/scrap on a shaky claim).")
        return report
    report.disposition = VERDICT_TO_DISPOSITION[report.verdict]
    if report.verdict == "ACCEPTABLE_WITH_MONITORING" and \
            not any(c.doc_type == "ipc_rule" for c in report.citations):
        report.verdict = "REWORK_REQUIRED"
        report.disposition = VERDICT_TO_DISPOSITION[report.verdict]
        _alert("Policy gate: acceptable verdict blocked (no IPC-A-610 citation retrieved) "
               "— route to human rework review.")
    return report

SYSTEM_PROMPT = """You are a senior PCB quality & rework engineer.
Analyze the detected defect strictly using the provided context.
Authority hierarchy (highest first; on conflict the higher source wins and you must note the conflict in line_alert):
  1. IPC-A-610 safety and clearance limits
  2. Board BOM
  3. Learned correction rules
  4. Historical repair logs
A correction rule or log must never weaken an IPC-A-610 Class 2/3 clearance or safety requirement.
1. Never invent pin numbers, voltage ratings, or IPC clauses not in the retrieved context.
2. If BOM for a designator is missing, state it was not found in the BOM.
3. Populate citations with exact source_id and doc_type used."""


class PCBRagEngine:
    def __init__(self, retriever, model_name: str = "gemini-2.5-flash", use_llm: bool | None = None,
                 client=None):
        """client: optional pre-built genai-style client (needs .models.generate_content).
        Injecting one forces LLM mode and makes the live path testable offline with a fake."""
        self.retriever, self.model_name = retriever, model_name
        self._client = client
        if client is not None:
            self.use_llm = True
        else:
            self.use_llm = bool(os.getenv("GEMINI_API_KEY")) if use_llm is None else use_llm
            if self.use_llm:
                from google import genai
                self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    @staticmethod
    def _format_context(bundle) -> str:
        out = []
        for group, items in bundle.items():
            body = "\n".join(f"- source_id: {i['id']} | meta: {i['metadata']}\n  content: {i['text']}" for i in items) \
                or "No matching records found."
            out.append(f"[{group.upper()}]\n{body}")
        return "\n\n".join(out)

    @staticmethod
    def _verify_citations(report: DiagnosisReport, bundle) -> DiagnosisReport:
        """Citation verification patch: drop hallucinated citations, repair excerpts.

        A citation survives only if its source_id was actually retrieved and its
        doc_type matches the bundle metadata; excerpt is reset to the real source
        text ([:240]) so every emitted citation is verbatim-checkable.
        """
        real = {h["id"]: h for items in bundle.values() for h in items}
        kept = []
        for c in report.citations:
            hit = real.get(c.source_id)
            if hit is None or hit["metadata"].get("doc_type", "") != c.doc_type:
                continue
            kept.append(Citation(source_id=c.source_id, doc_type=c.doc_type,
                                 excerpt=hit["text"][:240]))
        report.citations = kept
        return report

    def diagnose(self, detection: DefectDetection) -> DiagnosisReport:
        bundle = self.retriever.retrieve(detection)
        report = self._llm(detection, bundle) if self.use_llm else self._mock(detection, bundle)
        return apply_policy_gate(detection, self._verify_citations(report, bundle))

    # --- LLM path ---
    def _llm(self, detection, bundle):
        from google.genai import types
        prompt = (f"DETECTION EVENT:\n{detection.model_dump_json(indent=2)}\n\n"
                  f"RETRIEVED ENGINEERING CONTEXT:\n{self._format_context(bundle)}")
        resp = self._client.models.generate_content(
            model=self.model_name, contents=prompt,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json", response_schema=DiagnosisReport, temperature=0.1))
        return DiagnosisReport.model_validate_json(resp.text)

    # --- Offline grounded fallback (no invented facts; excerpted from retrieved docs) ---
    def _mock(self, d: DefectDetection, b) -> DiagnosisReport:
        flat = [h for v in b.values() for h in v]
        cites = [Citation(source_id=h["id"], doc_type=h["metadata"].get("doc_type", ""),
                          excerpt=h["text"][:240]) for h in flat]
        des = d.nearest_silkscreen or "unknown designator"
        bom = b["bom"][0]["text"] if b["bom"] else f"Designator {des} was not found in the BOM."
        ipc = b["ipc_rules"][0]["text"] if b["ipc_rules"] else "No IPC-A-610 rule retrieved for this defect type."
        log = b["repair_logs"][0]["text"] if b["repair_logs"] else ""
        corr = b["corrections"][0]["text"] if b.get("corrections") else ""
        # Verdict comes from the IPC family rule only — never from a correction/log
        # (authority hierarchy). Raw cv_class: 'open' = severed conductor -> REJECT;
        # 'mousebite'/'pinhole' = conductor damage -> REWORK (never the superficial pass).
        verdict = ("REJECT" if d.cv_class == "open"
                   else "REWORK_REQUIRED" if d.cv_class in ("mousebite", "pinhole")
                   else "ACCEPTABLE_WITH_MONITORING" if (d.defect_type == "hairline_scratch" and "superficial" in ipc.lower()
                   and "sever" not in ipc.split("superficial")[0][-80:].lower())
                   else "REWORK_REQUIRED" if d.defect_type != "hairline_scratch" else "REJECT")
        m = re.search(r"[Rr]ework:?\s*(.+)", log, re.S)
        step_list = [s.strip().rstrip(".") for s in m.group(1).split(", ") if s.strip()] if m else \
            (["Inspect under magnification and confirm conductor damage before deciding scrap vs rework.",
              "Raise ticket with board_id, bbox and crop image for senior engineer review."] if not log else [log[:300]])
        return DiagnosisReport(
            component_summary=f"{d.defect_type} (conf {d.confidence:.2f}) near {des}. {bom}",
            verdict=verdict, ipc_reference=ipc,
            root_cause_hypothesis=((log[:400] or "No historical log retrieved; treat as first occurrence, monitor recurrence.")
                                   + (f" Learned correction (subordinate to IPC/BOM): {corr[:200]}" if corr else "")),
            rework_steps=step_list,
            line_alert=("Recurring pattern in repair logs for this board/defect - check process before next batch."
                        if log else None),
            citations=cites)
