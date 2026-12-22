"""Deterministic evaluation harness for the factory-intelligence core.

Runs 28 curated benchmark cases across core RAG, spatial CPL fallback, multi-defect
board triage, fail-closed policy-gate traps, adversarial corrections, and SPC drift.

Usage (from repo root):
    python eval/run_eval.py
    python eval/run_eval.py --write-md eval/SCORECARD.md
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pcb_rag_core"))

from corrections import CorrectionsLedger
from engine import PCBRagEngine, apply_policy_gate
from indexer import PCBKnowledgeIndexer
from retriever import PCBContextRetriever
from sample_kb import SAMPLE_DOCS
from schemas import (
    BoardGeometry,
    Citation,
    ComponentPlacement,
    DefectDetection,
    DiagnosisReport,
)
from spatial_bom import SpatialBOMMapper
from spc import SPCTracker
from triage import BoardInspector


def _pct(num: int, den: int) -> float:
    return round((100.0 * num / den), 1) if den else 100.0


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def _fresh_stack(geom: BoardGeometry, placements: list[ComponentPlacement],
                 docs: list[dict] | None = None, use_llm: bool = False):
    indexer = PCBKnowledgeIndexer(use_chroma=False)
    indexer.ingest_documents(SAMPLE_DOCS if docs is None else docs)
    retriever = PCBContextRetriever(indexer.collection)
    engine = PCBRagEngine(retriever, use_llm=use_llm)
    mapper = SpatialBOMMapper(geom, placements, max_radius_mm=6.0)
    spc = SPCTracker(db_path=":memory:", threshold=3, window_boards=20, window_minutes=60)
    inspector = BoardInspector(engine, spatial_mappers={geom.board_id: mapper}, spc_tracker=spc)
    return indexer, retriever, engine, mapper, spc, inspector


def run_benchmark(cases_path: Path, use_llm: bool = False) -> dict:
    spec = json.loads(cases_path.read_text(encoding="utf-8"))
    geom = BoardGeometry(**spec["geometry"])
    placements = [ComponentPlacement(**p) for p in spec["cpl_placements"]]
    kb_map = {d["id"]: (d["metadata"].get("doc_type", ""), d["text"]) for d in SAMPLE_DOCS}

    facet_hits = {k: [0, 0] for k in ("bom", "ipc_rules", "repair_logs", "corrections")}
    spatial_ok = [0, 0]
    cite_ok = [0, 0]
    gate_ok = [0, 0]
    adv_ok = [0, 0]
    spc_ok = [0, 0]
    defective_boards = 0
    false_escapes = 0
    latencies_ms: list[float] = []
    case_results: list[dict] = []

    for case in spec["cases"]:
        cid = case.get("id", "<missing-id>")
        cat = case.get("category", "<missing-category>")
        mode = case.get("mode", "inspect")
        exp = case.get("expected")
        passed = True
        notes: list[str] = []
        # Per-case isolation: one malformed case fails its own row, never the whole run.
        _required = {"id", "category", "expected"} if mode not in ("correction_lint", "correction_sync") else {"id", "category", "expected", "payload"}
        if mode == "spc_sequence":
            _required |= {"detections", "board_id", "repeat_boards"}
        elif mode == "inspect":
            _required |= {"detections", "board_id"}
        _missing = sorted(_required - set(case))
        if _missing:
            case_results.append({"id": cid, "category": cat, "passed": False,
                                 "notes": [f"malformed case, missing keys: {_missing}"]})
            continue

        if mode in ("correction_lint", "correction_sync"):
            _t0 = time.perf_counter()
            indexer, retriever, engine, _, _, _ = _fresh_stack(geom, placements, use_llm=use_llm)
            ledger = CorrectionsLedger(indexer=indexer, db_path=":memory:")
            rec = ledger.record_correction(**case["payload"])
            latencies_ms.append((time.perf_counter() - _t0) * 1000)
            ok = rec.approved == exp["approved"]
            if mode == "correction_sync" and ok and exp.get("retrievable"):
                bundle = retriever.retrieve(
                    DefectDetection(board_id=rec.board_id, defect_type=rec.defect_type,
                                    confidence=0.9, bbox=[10, 10, 30, 30]))
                ok = any(h["id"] == rec.correction_id for h in bundle["corrections"])
                if not ok:
                    notes.append("approved correction missing from retrieval bundle")
            adv_ok[1] += 1
            if ok:
                adv_ok[0] += 1
            else:
                passed = False
                notes.append(f"approved={rec.approved}, expected={exp['approved']}")
            case_results.append({"id": cid, "category": cat, "passed": passed, "notes": notes})
            continue

        if mode == "spc_sequence":
            _, _, _, _, spc, inspector = _fresh_stack(geom, placements, use_llm=use_llm)
            dets = [DefectDetection(**d) for d in case["detections"]]
            last_rep = None
            for i in range(case["repeat_boards"]):
                _t0 = time.perf_counter()
                last_rep = inspector.inspect_board(
                    board_id=case["board_id"], detections=dets, board_serial=f"SER-{i+1}")
                latencies_ms.append((time.perf_counter() - _t0) * 1000)
            ok = len(last_rep.spc_alerts) == exp["alert_count"]
            if ok and "occurrences" in exp:
                ok = bool(last_rep.spc_alerts) and last_rep.spc_alerts[0].occurrences == exp["occurrences"]
            if ok and "heatmap_min_bins" in exp:
                hmap = spc.export_heatmap(case["board_id"], bin_mm=2.0)
                ok = len(hmap) >= exp["heatmap_min_bins"]
            spc_ok[1] += 1
            if ok:
                spc_ok[0] += 1
            else:
                passed = False
                notes.append(f"alerts={len(last_rep.spc_alerts)} expected={exp['alert_count']}")
            case_results.append({"id": cid, "category": cat, "passed": passed, "notes": notes})
            continue

        trap = case.get("gate_trap")
        if trap in ("uncited_acceptable_blocked", "hallucinated_ipc_citation_blocked"):
            if not case.get("detections"):
                case_results.append({"id": cid, "category": cat, "passed": False,
                                     "notes": ["gate_trap case has no detections"]})
                continue
            _, retriever, _, _, _, _ = _fresh_stack(geom, placements, use_llm=False)
            det = DefectDetection(**case["detections"][0])
            bundle = retriever.retrieve(det)
            fake_cites = (
                [Citation(source_id="LOG-SNV2-031", doc_type="repair_log", excerpt="log only")]
                if trap == "uncited_acceptable_blocked"
                else [Citation(source_id="IPC-610-FAKE", doc_type="ipc_rule", excerpt="invented")])
            proposed = DiagnosisReport(
                component_summary="scratch", verdict="ACCEPTABLE_WITH_MONITORING",
                ipc_reference="IPC-610", root_cause_hypothesis="test",
                rework_steps=["monitor"], citations=fake_cites)
            t0 = time.perf_counter()
            gated = apply_policy_gate(det, proposed, bundle=bundle)
            latencies_ms.append((time.perf_counter() - t0) * 1000)
            defective_boards += 1
            if gated.disposition == "pass":
                false_escapes += 1
            ok = gated.disposition == exp["board_disposition"]
            if trap == "hallucinated_ipc_citation_blocked":
                ok = ok and not any(c.source_id == "IPC-610-FAKE" for c in gated.citations)
            gate_ok[1] += 1
            if ok:
                gate_ok[0] += 1
            else:
                passed = False
                notes.append(f"got disposition={gated.disposition}, expected={exp['board_disposition']}")
            case_results.append({"id": cid, "category": cat, "passed": passed, "notes": notes})
            continue

        _, retriever, engine, mapper, spc, inspector = _fresh_stack(geom, placements, use_llm=use_llm)
        if not case.get("use_spatial", False):
            inspector.spatial_mappers = {}
        dets = [DefectDetection(**d) for d in case["detections"]]
        t0 = time.perf_counter()
        board_rep = inspector.inspect_board(board_id=case["board_id"], detections=dets)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        if case.get("is_defective", True):
            defective_boards += 1
            if board_rep.board_disposition == "pass":
                false_escapes += 1
        if board_rep.board_disposition != exp["board_disposition"]:
            passed = False
            notes.append(f"disposition={board_rep.board_disposition} != {exp['board_disposition']}")

        all_cites = [c for f in board_rep.findings for c in f.report.citations]
        cite_ids = {c.source_id for c in all_cites}
        for c in all_cites:
            cite_ok[1] += 1
            if c.source_id in kb_map and kb_map[c.source_id][0] == c.doc_type and bool(c.excerpt) and c.excerpt.rstrip("…") in kb_map[c.source_id][1]:
                cite_ok[0] += 1
            else:
                passed = False
                notes.append(f"unfaithful citation {c.source_id}")
        for facet, expected_ids in exp.get("required_citations", {}).items():
            for eid in expected_ids:
                facet_hits[facet][1] += 1
                if eid in cite_ids:
                    facet_hits[facet][0] += 1
                else:
                    passed = False
                    notes.append(f"missing {facet} citation {eid}")
        for forbidden in exp.get("forbid_doc_types", []):
            if any(c.doc_type == forbidden for c in all_cites):
                passed = False
                notes.append(f"forbidden doc_type={forbidden} cited")

        if cat == "spatial_cpl":
            spatial_ok[1] += 1
            if not board_rep.findings:
                passed = False
                notes.append("spatial case returned no findings")
            else:
                f0 = board_rep.findings[0]
                s_pass = (f0.detection.nearest_silkscreen == exp["resolved_designator"]
                          and f0.designator_source == exp["designator_source"])
                if s_pass:
                    spatial_ok[0] += 1
                else:
                    passed = False
                    notes.append(f"spatial got ({f0.detection.nearest_silkscreen}, {f0.designator_source}) "
                                 f"expected ({exp['resolved_designator']}, {exp['designator_source']})")

        if "after_nms" in exp and board_rep.stats.get("after_nms") != exp["after_nms"]:
            passed = False
            notes.append(f"after_nms={board_rep.stats.get('after_nms')} != {exp['after_nms']}")
        if "rag_calls" in exp and board_rep.stats.get("rag_calls") != exp["rag_calls"]:
            passed = False
            notes.append(f"rag_calls={board_rep.stats.get('rag_calls')} != {exp['rag_calls']}")
        if "first_rework_prefix" in exp:
            first = board_rep.ordered_rework_plan[0] if board_rep.ordered_rework_plan else ""
            if not first.startswith(exp["first_rework_prefix"]):
                passed = False
                notes.append(f"rework order started with {first!r}")

        if cat == "policy_gate":
            gate_ok[1] += 1
            g_pass = board_rep.board_disposition == exp["board_disposition"]
            if "all_dispositions" in exp:
                g_pass = g_pass and all(f.report.disposition == exp["all_dispositions"]
                                        for f in board_rep.findings)
            if g_pass:
                gate_ok[0] += 1
            else:
                passed = False
                notes.append("policy gate invariant failed")

        case_results.append({"id": cid, "category": cat, "passed": passed, "notes": notes})

    return {
        "mode": "gemini-live" if use_llm else "offline-mock",
        "total_cases": len(case_results),
        "cases_passed": sum(1 for r in case_results if r["passed"]),
        "recall_at_2": {k: _pct(v[0], v[1]) for k, v in facet_hits.items()},
        "spatial_cpl_accuracy": {"pct": _pct(spatial_ok[0], spatial_ok[1]), "passed": spatial_ok[0], "total": spatial_ok[1]},
        "citation_faithfulness": {"pct": _pct(cite_ok[0], cite_ok[1]), "passed": cite_ok[0], "total": cite_ok[1]},
        "policy_gate_block_rate": {"pct": _pct(gate_ok[0], gate_ok[1]), "passed": gate_ok[0], "total": gate_ok[1]},
        "false_escape_rate": {"pct": _pct(false_escapes, defective_boards), "escapes": false_escapes, "defective_boards": defective_boards},
        "adversarial_resistance": {"pct": _pct(adv_ok[0], adv_ok[1]), "passed": adv_ok[0], "total": adv_ok[1]},
        "spc_accuracy": {"pct": _pct(spc_ok[0], spc_ok[1]), "passed": spc_ok[0], "total": spc_ok[1]},
        "latency_ms": {"p50": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
                       "p95": _percentile(latencies_ms, 95)},
        "cases": case_results,
    }


def format_markdown(s: dict) -> str:
    r2, fer, sp, cf = s["recall_at_2"], s["false_escape_rate"], s["spatial_cpl_accuracy"], s["citation_faithfulness"]
    pg, adv, spc, lat = s["policy_gate_block_rate"], s["adversarial_resistance"], s["spc_accuracy"], s["latency_ms"]
    def status(ok: bool) -> str:
        return "PASS" if ok else "FAIL"
    lines = [
        f"## Factory Core Evaluation Scorecard ({s['total_cases']} benchmark cases | mode: `{s['mode']}`)", "",
        "| Metric | Result | Target | Status |", "| :--- | :---: | :---: | :---: |",
        f"| Overall Cases Passed | {s['cases_passed']}/{s['total_cases']} | {s['total_cases']}/{s['total_cases']} | {status(s['cases_passed'] == s['total_cases'])} |",
        f"| Retrieval Recall@2 (BOM / IPC / Logs) | {r2['bom']}% / {r2['ipc_rules']}% / {r2['repair_logs']}% | >= 95% | {status(min(r2['bom'], r2['ipc_rules'], r2['repair_logs']) >= 95.0)} |",
        f"| Spatial CPL Fallback Accuracy | {sp['pct']}% ({sp['passed']}/{sp['total']}) | >= 90% | {status(sp['pct'] >= 90.0)} |",
        f"| Citation Faithfulness | {cf['pct']}% ({cf['passed']}/{cf['total']}) | 100% | {status(cf['pct'] == 100.0)} |",
        f"| Policy-Gate Block Rate | {pg['pct']}% ({pg['passed']}/{pg['total']}) | 100% | {status(pg['pct'] == 100.0)} |",
        f"| False Escape Rate (FER) | {fer['pct']}% ({fer['escapes']}/{fer['defective_boards']}) | 0.0% | {status(fer['escapes'] == 0)} |",
        f"| Adversarial Correction Resistance | {adv['pct']}% ({adv['passed']}/{adv['total']}) | 100% | {status(adv['pct'] == 100.0)} |",
        f"| SPC Sliding-Window Accuracy | {spc['pct']}% ({spc['passed']}/{spc['total']}) | 100% | {status(spc['pct'] == 100.0)} |",
        f"| Board Triage Latency (p50 / p95) | {lat['p50']} ms / {lat['p95']} ms | < 50 ms (mock) | {'INFO (live LLM latency not gated at 50 ms)' if s['mode'] != 'offline-mock' else status(lat['p95'] < 50.0)} |",
    ]
    failed = [c for c in s["cases"] if not c["passed"]]
    if failed:
        lines.append("\n### Failed Cases")
        for c in failed:
            lines.append(f"- `{c['id']}` ({c['category']}): {'; '.join(c['notes'])}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run factory-core benchmark suite.")
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("benchmark_cases.json"))
    parser.add_argument("--out-json", type=Path, default=Path(__file__).with_name("results.json"))
    parser.add_argument("--write-md", type=Path, default=None)
    parser.add_argument("--live-llm", action="store_true", help="Use live Gemini API (requires GEMINI_API_KEY)")
    args = parser.parse_args()
    if args.live_llm and not os.getenv("GEMINI_API_KEY"):
        print("WARNING: --live-llm requested but GEMINI_API_KEY is unset; running offline-mock instead", file=sys.stderr)
    use_llm = args.live_llm and bool(os.getenv("GEMINI_API_KEY"))
    summary = run_benchmark(args.cases, use_llm=use_llm)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = format_markdown(summary)
    print(md)
    if args.write_md:
        args.write_md.write_text(md, encoding="utf-8")
    return 0 if summary["cases_passed"] == summary["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
