# 06 — RAG Design (Core Component — implemented)
Code: `pcb_rag_core/{schemas,indexer,retriever,engine,sample_kb,run_test}.py` · Implements FR-04..11,15.

## 1. Why RAG here
YOLO outputs coordinates only: *"bridge at [412,288] 94%"*. Technician still needs: which part/pins, which IPC rule, proven fix, recurrence cause. RAG grounds an LLM in shop documents so the report is checkable, not plausible-sounding.

## 2. Knowledge base & chunk schema
Every chunk: `{id, text, metadata:{doc_type, board_id, defect_type, designator}}`
| doc_type | Content | board_id | defect_type |
|---|---|---|---|
| `bom` | one component per chunk: function, pins, rails it can short/kill | specific board | `any` |
| `ipc_rule` | IPC-A-610 pass/rework/reject criterion per defect class | `ALL` | specific |
| `repair_log` | past incident: root cause + concrete rework (temps, tools, verify) | specific | specific |
Starter `sample_kb.py`: 9 docs for `SENSOR-NODE-V2` (U4=LDO, R12=I2C pull-up, C22=decoupling; 3 IPC; 3 logs).

## 3. Multi-facet retrieval (`retriever.py`) — the core idea
One broad search fails (wrong board's U4; misses IPC threshold). Per detection, 3 filtered lookups:
| Facet | Filter | Query |
|---|---|---|
| BOM | `doc_type=bom ∧ board_id ∧ designator?` | `Component {des} function pins electrical specs` |
| IPC | `doc_type=ipc_rule ∧ defect_type` | `IPC-A-610 acceptance criteria for {defect_type}` |
| Logs | `doc_type=repair_log ∧ board_id ∧ defect_type` | `{defect_type} near {des} root cause rework fix` |
| Corrections | `doc_type=correction ∧ board_id ∧ defect_type` | inspector-learned rules; **authority below BOM/IPC** (see §5) |
`designator` absent ⇒ BOM facet = `[]` (never guess a component). Any facet may return `[]` — report discloses the gap (FR-10).

## 4. Indexer (`indexer.py`)
ChromaDB persistent collection `pcb_engineering_kb` (cosine, default embeddings) when installed; otherwise in-memory collection implementing the same `upsert/query(where)` subset (keyword-scored). Same retriever code runs on both — verified.

## 5. Engine (`engine.py`)
- **Live mode** (`GEMINI_API_KEY` set): Gemini, `temperature=0.1`, `response_schema=DiagnosisReport`, system prompt forbids inventing pins/voltages/clauses, requires citations from context blocks.
- **Mock mode** (no key / offline / tests): deterministic excerptor — verdict rule + text copied/trimmed from retrieved docs only, citations = actual hits. Proves contract & retrieval with zero cost; **not** for production advice. Mock verdict is severity-aware demo heuristic (hairline: cosmetic+superficial→ACCEPTABLE, major/critical→REJECT, else REWORK; `open`→REJECT, `mousebite`/`pinhole`→REWORK) — live model must judge conductor damage from crop/context. Citation verification (`verify_citations`, also inside `apply_policy_gate(bundle=…)`) drops hallucinated/wrong-type citations before gating.
- Output always validated by pydantic; empty citations ⇒ treat as failure, escalate.
- **Authority hierarchy (precedence on conflict):** IPC-A-610 safety/clearance limits > Board BOM > Learned correction rules > Historical repair logs. Stated in SYSTEM_PROMPT (conflicts must be noted in `line_alert`); mock verdict derives from the IPC family rule only, corrections append as subordinate context. A correction must never weaken a Class 2/3 clearance requirement.
- **Policy gate (fail-closed, from SolderSight reference — docs/10):** `engine.py:apply_policy_gate()` post-checks every report (LLM and mock): `disposition` (pass/rework/scrap/hold) is re-derived from `verdict`, never trusted from the LLM; detection confidence <0.5 (incl. the [0.25,0.50) band) ⇒ `HOLD_FOR_HUMAN_REVIEW` regardless of proposed verdict — never pass *or* scrap on a shaky claim; `ACCEPTABLE_WITH_MONITORING` additionally requires an `ipc_rule` citation, else `REWORK_REQUIRED`. This is the False-Escape guard at the RAG layer.

## 6. Ingestion (FR-13) — implemented in `ingest.py`
BOM CSV (one chunk per designator, multi-designator rows split; flexible header names) · datasheet/IPC PDF via pypdf + plain text (paragraph chunks ≤1200 chars, caller tags `doc_type/defect_type/designator`) · log/correction exports reuse the text chunker with `doc_type=repair_log|correction`. Entry points: `docs_from_bom_csv`, `docs_from_pdf`, `docs_from_text`, `docs_from_file` → feed `indexer.ingest_documents()`. Chunking rule: one component / one rule / one incident per chunk — retrieval filters are only useful if chunks are atomic. Live-LLM path is testable offline via client injection (`PCBRagEngine(..., client=fake)`).

## 7. Verify
`python pcb_rag_core/run_test.py` → 3 mock detections (bridge/U4, missing/R12, scratch/none) each yield cited reports; scratch case demonstrates no-designator ⇒ no BOM citation. Requires only `pydantic` (+ optional `chromadb`, `google-genai`).
