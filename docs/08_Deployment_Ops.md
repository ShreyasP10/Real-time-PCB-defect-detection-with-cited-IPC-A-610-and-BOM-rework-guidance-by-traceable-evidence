# 08 — Deployment & Ops
## 1. Run the core (today, verified)
```bash
pip install -r requirements.txt   # pydantic enough for mock mode; chromadb/google-genai optional
python pcb_rag_core/run_test.py    # 3 mock detections -> cited reports (memory backend if no ChromaDB)
# live LLM:  set GEMINI_API_KEY=...  (PowerShell: $env:GEMINI_API_KEY="...")
```
## 2. Env vars
| Var | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | live mode only | unset ⇒ mock engine (NFR-03) |
| `CHROMA_PERSIST_DIR` | no | Chroma persist dir (explicit `persist_dir=` arg wins; default is repo-root `pcb_chroma_db/`, CWD-independent) |
| `GEMINI_MODEL` | no | Gemini model override (default `gemini-2.5-flash`) |

## 3. Future app deployment
FastAPI `POST /inspect` (04) on laptop/server on shop LAN (phone same Wi-Fi) or cloud; phone = mobile web page (WebRTC or photo upload). Dockerize api+Chroma volume; CV model artifact versioned with eval report (mAP/FER) attached — **no model ships without its eval numbers** (05).

## 4. Latency budget (NFR-01)
CV ≤100 ms · OCR ≤150 ms · 3 facet queries ≤200 ms · LLM ≤2.5 s (only on confirmed event, not per streamed frame) → p95 ≤3 s for snap-and-inspect.

## 5. Monitoring & quality loops
- Log per FR-14: board, bbox/crop, verdict, citations, latency, mode.
- Weekly: sample reports → citation audit (TC-09); track recurrence alerts (FR-11) dropping after process fix.
- Any confirmed false escape ⇒ incident: freeze threshold/model, root-cause (05 §4), re-eval before re-release. FER, not uptime, is the paging metric.
- KB updates versioned like code (review diffs; a wrong BOM chunk = wrong advice at scale).

## 6. Security
Keys in env/secret store only · phone uploads over LAN/HTTPS · LLM receives retrieved excerpts + detection JSON, never full board photos unless VLM mode explicitly enabled · technician sees excerpts, not raw prompts.
