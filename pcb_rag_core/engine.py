"""Grounded synthesis. Gemini (structured JSON) if GEMINI_API_KEY set, else deterministic mock.

Mock mode = offline/demo/testing only. It still only uses retrieved text and attaches real citations,
so the contract is fully exercised without any API key. See docs/07_RAG_Design.md §5.
"""
import os, re
try:
    from schemas import Citation, DefectDetection, DiagnosisReport
except ImportError:
    from .schemas import Citation, DefectDetection, DiagnosisReport

SYSTEM_PROMPT = """You are a senior PCB quality & rework engineer.
Analyze the detected defect strictly using the provided BOM, IPC-A-610 rules, and repair logs.
1. Never invent pin numbers, voltage ratings, or IPC clauses not in the retrieved context.
2. If BOM for a designator is missing, state it was not found in the BOM.
3. Populate citations with exact source_id and doc_type used."""


class PCBRagEngine:
    def __init__(self, retriever, model_name: str = "gemini-2.5-flash", use_llm: bool | None = None):
        self.retriever, self.model_name = retriever, model_name
        self.use_llm = bool(os.getenv("GEMINI_API_KEY")) if use_llm is None else use_llm
        self._client = None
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

    def diagnose(self, detection: DefectDetection) -> DiagnosisReport:
        bundle = self.retriever.retrieve(detection)
        return self._llm(detection, bundle) if self.use_llm else self._mock(detection, bundle)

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
        verdict = ("ACCEPTABLE_WITH_MONITORING" if (d.defect_type == "hairline_scratch" and "superficial" in ipc.lower()
                   and "sever" not in ipc.split("superficial")[0][-80:].lower())
                   else "REWORK_REQUIRED" if d.defect_type != "hairline_scratch" else "REJECT")
        m = re.search(r"[Rr]ework:?\s*(.+)", log, re.S)
        step_list = [s.strip().rstrip(".") for s in m.group(1).split(", ") if s.strip()] if m else \
            (["Inspect under magnification and confirm conductor damage before deciding scrap vs rework.",
              "Raise ticket with board_id, bbox and crop image for senior engineer review."] if not log else [log[:300]])
        return DiagnosisReport(
            component_summary=f"{d.defect_type} (conf {d.confidence:.2f}) near {des}. {bom}",
            verdict=verdict, ipc_reference=ipc,
            root_cause_hypothesis=log[:400] or "No historical log retrieved; treat as first occurrence, monitor recurrence.",
            rework_steps=step_list,
            line_alert=("Recurring pattern in repair logs for this board/defect - check process before next batch."
                        if log else None),
            citations=cites)
