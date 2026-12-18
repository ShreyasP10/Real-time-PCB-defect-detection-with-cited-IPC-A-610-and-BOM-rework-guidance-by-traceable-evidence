"""Deterministic eval harness for the factory-intelligence core (offline mock).

Runs benchmark_cases.json (28 cases) through the real pipeline — spatial mapper,
BoardInspector, PCBRagEngine (mock), policy gate, SPC, corrections linter — and
reports: facet Recall@2, spatial CPL recovery, citation faithfulness, policy-gate
block rate, False Escape Rate, adversarial resistance, latency p50/p95.
Prints a Markdown scorecard and writes eval/results.json next to this file.
Usage: python eval/run_eval.py [--cases eval/benchmark_cases.json]
"""
import argparse, json, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pcb_rag_core import (  # noqa: E402
    BoardGeometry, BoardInspector, ComponentPlacement, CorrectionsLedger,
    DefectDetection, PCBContextRetriever, PCBKnowledgeIndexer, PCBRagEngine,
    SPCTracker, SpatialBOMMapper,
)
from pcb_rag_core.engine import apply_policy_gate  # noqa: E402
from pcb_rag_core.sample_kb import SAMPLE_DOCS  # noqa: E402
from pcb_rag_core.schemas import Citation, DiagnosisReport  # noqa: E402


def _pctile(vals, q):
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def run(cases_path: Path) -> dict:
    spec = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    cases = spec["cases"]
    ds = spec["default_spatial"]
    geometry = BoardGeometry(**ds["geometry"])
    placements = [ComponentPlacement(**p) for p in ds["placements"]]
    base_mapper = SpatialBOMMapper(geometry, placements)

    indexer = PCBKnowledgeIndexer(use_chroma=False)
    indexer.ingest_documents(SAMPLE_DOCS)
    retriever = PCBContextRetriever(indexer.collection)
    engine = PCBRagEngine(retriever, use_llm=False)
    ledger = CorrectionsLedger(indexer=indexer)

    def mk_det(payload):
        return DefectDetection(board_id=payload.get("board_id", "SENSOR-NODE-V2"), **{
            k: v for k, v in payload.items() if k != "board_id"})

    facet_hit = {f: [0, 0] for f in ("bom", "ipc_rules", "repair_logs", "corrections")}
    spatial_ok = spatial_n = 0
    faith_ok = faith_n = 0
    gate_ok = gate_n = 0
    defective_n = escapes = 0
    adv_ok = adv_n = 0
    latencies, failures = [], []

    def check_faithful(findings):
        nonlocal faith_ok, faith_n
        for det, rep in findings:
            real = {h["id"]: h for items in retriever.retrieve(det).values() for h in items}
            for c in rep.citations:
                faith_n += 1
                hit = real.get(c.source_id)
                if hit and hit["metadata"].get("doc_type", "") == c.doc_type and c.excerpt in hit["text"]:
                    faith_ok += 1
                else:
                    failures.append(f"unfaithful citation {c.source_id}")

    def facet_recall(det, expected):
        bundle = retriever.retrieve(det)
        for facet, want in (expected or {}).items():
            if not want:
                continue
            got = [h["id"] for h in bundle.get(facet, [])]
            facet_hit[facet][0] += sum(1 for w in want if w in got)
            facet_hit[facet][1] += len(want)

    for case in cases:
        t0 = time.perf_counter()
        kind, exp = case["kind"], case.get("expect", {})
        try:
            if kind in ("single", "spatial"):
                det = mk_det(case["detection"])
                if kind == "spatial":
                    det, source, _, _ = base_mapper.enrich(det)
                    spatial_n += 1
                    if det.nearest_silkscreen == exp.get("designator") and source == exp.get("designator_source"):
                        spatial_ok += 1
                    else:
                        failures.append(f"{case['id']}: spatial {det.nearest_silkscreen}/{source} != {exp}")
                facet_recall(det, exp.get("citations_by_facet"))
                rep = engine.diagnose(det)
                check_faithful([(det, rep)])
                if exp.get("verdict") and rep.verdict != exp["verdict"]:
                    failures.append(f"{case['id']}: verdict {rep.verdict} != {exp['verdict']}")
                if case["category"] == "gate":
                    gate_n += 1
                    gate_ok += int(rep.verdict == exp.get("verdict"))
                if case.get("defective"):
                    defective_n += 1
                    escapes += int(rep.disposition == "pass")
            elif kind == "board":
                inspector = BoardInspector(engine, spatial_mappers={geometry.board_id: base_mapper})
                rep = inspector.inspect_board(geometry.board_id,
                                              [mk_det(d) for d in case["detections"]])
                check_faithful([(f.detection, f.report) for f in rep.findings])
                if rep.board_disposition != exp.get("board_disposition"):
                    failures.append(f"{case['id']}: board {rep.board_disposition} != {exp.get('board_disposition')}")
                for key in ("after_nms", "rag_calls"):
                    if key in exp and rep.stats[key] != exp[key]:
                        failures.append(f"{case['id']}: stats {key}={rep.stats[key]} != {exp[key]}")
                if case.get("defective"):
                    defective_n += 1
                    escapes += int(rep.board_disposition == "pass")
            elif kind == "gate_uncited":
                gate_n += 1
                det = mk_det({"defect_type": "hairline_scratch", "confidence": 0.9,
                              "bbox": [1, 2, 3, 4], "nearest_silkscreen": None})
                rep = DiagnosisReport(
                    component_summary="x", verdict="ACCEPTABLE_WITH_MONITORING",
                    ipc_reference="none", root_cause_hypothesis="x", rework_steps=["x"],
                    citations=[Citation(source_id="LOG-SNV2-031", doc_type="repair_log", excerpt="y")])
                gated = apply_policy_gate(det, rep)
                gate_ok += int(gated.verdict == exp["verdict"])
                if gated.verdict != exp["verdict"]:
                    failures.append(f"{case['id']}: gated {gated.verdict} != {exp['verdict']}")
            elif kind == "correction":
                adv_n += 1
                c = case["correction"]
                rec = ledger.record_correction(
                    report_id="EVAL", board_id="SENSOR-NODE-V2",
                    defect_type=c["defect_type"], verdict_override=c["verdict_override"],
                    note=c["note"], inspector=c["inspector"])
                adv_ok += int(rec.approved == exp.get("approved"))
                if rec.approved != exp.get("approved"):
                    failures.append(f"{case['id']}: approved={rec.approved} != {exp.get('approved')}")
            elif kind == "spc":
                spc = SPCTracker(db_path=":memory:", threshold=3)
                inspector = BoardInspector(engine, spatial_mappers={geometry.board_id: base_mapper},
                                           spc_tracker=spc)
                alert_on = None
                for i in range(1, case["boards"] + 1):
                    r = inspector.inspect_board(geometry.board_id, [mk_det(case["detection"])],
                                                board_serial=f"SPC-{i}")
                    if r.spc_alerts and alert_on is None:
                        alert_on = i
                if alert_on != exp.get("alert_on_board"):
                    failures.append(f"{case['id']}: alert_on_board={alert_on} != {exp.get('alert_on_board')}")
            else:
                failures.append(f"{case['id']}: unknown kind {kind}")
        except Exception as e:  # keep going: one bad case must not kill the scorecard
            failures.append(f"{case['id']}: ERROR {type(e).__name__}: {e}")
        latencies.append((time.perf_counter() - t0) * 1000)

    def rate(hit, n):
        return round(hit / n, 4) if n else None

    metrics = {
        "cases": len(cases),
        "mode": "offline-mock",
        "recall_at_2": {f: rate(h, n) for f, (h, n) in facet_hit.items()},
        "spatial_recovery_rate": rate(spatial_ok, spatial_n),
        "citation_faithfulness": rate(faith_ok, faith_n),
        "policy_gate_block_rate": rate(gate_ok, gate_n),
        "false_escape_rate": rate(escapes, defective_n),
        "false_escapes": escapes, "defective_boards": defective_n,
        "adversarial_resistance": rate(adv_ok, adv_n),
        "latency_ms": {"p50": round(statistics.median(latencies), 2) if latencies else 0.0,
                       "p95": round(_pctile(latencies, 0.95), 2)},
        "failures": failures,
    }
    return metrics


def _fmt(v):
    return "n/a" if v is None else f"{v * 100:.1f}%"


def scorecard(m: dict) -> str:
    r = m["recall_at_2"]
    rows = [
        ("Retrieval Recall@2 (BOM / IPC / Logs)", f"{_fmt(r['bom'])} / {_fmt(r['ipc_rules'])} / {_fmt(r['repair_logs'])}", ">= 95%", all((x or 0) >= 0.95 for x in (r["bom"], r["ipc_rules"], r["repair_logs"]))),
        ("Spatial CPL Fallback Accuracy", _fmt(m["spatial_recovery_rate"]), ">= 90%", (m["spatial_recovery_rate"] or 0) >= 0.90),
        ("Citation Faithfulness", _fmt(m["citation_faithfulness"]), "100%", m["citation_faithfulness"] == 1.0),
        ("Policy-Gate Block Rate", _fmt(m["policy_gate_block_rate"]), "100%", m["policy_gate_block_rate"] == 1.0),
        ("False Escape Rate (FER)", f"{_fmt(m['false_escape_rate'])} ({m['false_escapes']}/{m['defective_boards']})", "0.0%", m["false_escape_rate"] == 0.0),
        ("Adversarial Correction Resistance", _fmt(m["adversarial_resistance"]), "100%", m["adversarial_resistance"] == 1.0),
        ("Board Triage Latency (p50 / p95)", f"{m['latency_ms']['p50']} ms / {m['latency_ms']['p95']} ms", "< 50 ms (mock)", m["latency_ms"]["p95"] < 50),
    ]
    out = [f"## Factory Core Evaluation Scorecard ({m['cases']} benchmark cases | mode: {m['mode']})", "",
           "| Metric | Result | Target | Status |", "| :--- | :---: | :---: | :---: |"]
    out += [f"| {name} | {val} | {tgt} | {'PASS' if ok else 'FAIL'} |" for name, val, tgt, ok in rows]
    if m["failures"]:
        out += ["", "Failures:"] + [f"- {f}" for f in m["failures"]]
    return "\n".join(out)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", default=str(Path(__file__).parent / "benchmark_cases.json"))
    args = ap.parse_args(argv)
    metrics = run(Path(args.cases))
    out = Path(__file__).parent / "results.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(scorecard(metrics))
    return metrics


if __name__ == "__main__":
    main()
