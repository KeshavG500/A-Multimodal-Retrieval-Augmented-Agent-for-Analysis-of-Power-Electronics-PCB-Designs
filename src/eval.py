"""End-to-end and component evaluation suite for PCB-RAG."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import faults
import graph
import kb_build
import kicad_ingest

N_RECALL = 20
N_E2E = 3
SLEEP_S = 20

BASE = Path("/content/drive/MyDrive/PCB-RAG")
SUBSET_PATH = BASE / "data" / "subset.json"
KB_COMP_PATH = BASE / "data" / "kb_components.json"
KB_DIR = BASE / "kb"
CHROMA_DIR = BASE / "chroma_db"
YOLO_WEIGHTS = BASE / "runs" / "components-3" / "weights" / "best.pt"
YOLO_DATA_YAML = BASE / "data" / "pcb_components" / "data.yaml"
EVAL_BOARDS_DIR = Path("/content/eval_boards")
EVAL_RESULTS_JSON = BASE / "runs" / "eval_results.json"
RESULTS_MD = BASE / "results.md"

_PWR_RE = re.compile(r"^(?:[+\-].*|GND.*|VCC.*|VDD.*|VSS.*|VEE.*|PWR_FLAG.*)$", re.I)
_PDF_ALIASES = {"l7805": "lm7805", "l298n": "l298"}
_CITE_RE = re.compile(r"\[S(\d+)\]")
_NUM_UNIT_RE = re.compile(r"(?<!\w)\d+(?:\.\d+)?\s*(?:mA|kHz|MHz|ohm|°C|V|A|W)(?!\w)", re.I)


def _norm_alnum(text: str) -> str:
    """Normalize text to lowercase letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _save_partial(results: dict[str, Any]) -> None:
    """Persist intermediate evaluation results to JSON."""
    EVAL_RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    EVAL_RESULTS_JSON.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")


def _load_boards() -> list[dict[str, Any]]:
    """Load subset.json, print dataset keys, and materialize .kicad_sch files."""
    data = json.loads(SUBSET_PATH.read_text(encoding="utf-8"))
    if data:
        print("subset.json keys:", list(data[0].keys()))
    EVAL_BOARDS_DIR.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(data):
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(b.get("name", f"board_{i}")))
        sch_path = EVAL_BOARDS_DIR / f"{i:02d}_{safe}.kicad_sch"
        if b.get("schematic"):
            sch_path.write_text(str(b["schematic"]), encoding="utf-8")
        b["_sch_path"] = str(sch_path)
    return data


def eval_parser_recall(boards: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare normalised lib_id names against dataset components for N_RECALL boards."""
    def _norm(items: list[Any], from_parsed: bool) -> set[str]:
        out: set[str] = set()
        for x in items:
            raw = (x.get("lib_id") if from_parsed else (x.get("lib_id") or x.get("name") or x.get("value") or "")) if isinstance(x, dict) else str(x)
            name = str(raw or "").split(":")[-1].strip()
            if name and not _PWR_RE.match(name):
                out.add(name.lower())
        return out

    rows: list[dict[str, float | str]] = []
    for b in boards[:N_RECALL]:
        parsed = kicad_ingest.ingest_kicad(b["_sch_path"])
        pred = _norm(parsed.get("components", []), from_parsed=True)
        gt = _norm(b.get("components", []), from_parsed=False)
        tp = len(pred & gt)
        rec = tp / len(gt) if gt else (1.0 if not pred else 0.0)
        prec = tp / len(pred) if pred else (1.0 if not gt else 0.0)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        rows.append({"name": b.get("name", ""), "precision": prec, "recall": rec, "f1": f1})
    n = max(len(rows), 1)
    return {
        "n_boards": len(rows),
        "mean_precision": round(sum(r["precision"] for r in rows) / n, 4),
        "mean_recall": round(sum(r["recall"] for r in rows) / n, 4),
        "mean_f1": round(sum(r["f1"] for r in rows) / n, 4),
    }


def eval_retrieval_hit3() -> dict[str, Any]:
    """Measure Hit@1 and Hit@3 using top_k=40 + graph._part_variants_regex filtering."""
    raw = json.loads(KB_COMP_PATH.read_text(encoding="utf-8"))
    print("kb_components.json type/sample:", type(raw).__name__, raw[:2] if isinstance(raw, list) else list(raw.keys())[:5])
    items = raw if isinstance(raw, list) else list(raw.values())
    pdfs = list(KB_DIR.rglob("*.pdf"))
    hit1, hit3, evaluated, skipped, misses = 0, 0, 0, [], []

    for entry in items:
        pn = (entry.get("part_number") or entry.get("name") or "" if isinstance(entry, dict) else str(entry)).strip()
        if not pn:
            continue
        target_key = _norm_alnum(_PDF_ALIASES.get(pn.lower(), pn))
        pn_key = _norm_alnum(pn)
        expected_pdfs = [_norm_alnum(p.name) for p in pdfs if target_key in _norm_alnum(p.name) or pn_key in _norm_alnum(p.name)]
        if not expected_pdfs:
            skipped.append(pn)
            continue

        evaluated += 1
        q = f"{pn} absolute maximum ratings and electrical characteristics"
        hits = kb_build.query_knowledge_base([q], top_k=40, chroma_dir=CHROMA_DIR)
        pat = graph._part_variants_regex(pn)
        filtered = [h for h in hits if pat.search(f"{h.get('source', '')} {h.get('text', '')}")][:3]
        top_sources = [_norm_alnum(Path(str(h.get("source", ""))).name) for h in filtered]
        is_hit = lambda src: any(exp in src or src in exp for exp in expected_pdfs)

        if top_sources and is_hit(top_sources[0]):
            hit1 += 1
        if any(is_hit(s) for s in top_sources):
            hit3 += 1
        else:
            misses.append(pn)

    res = {
        "evaluated": evaluated, "skipped_count": len(skipped), "skipped_parts": skipped,
        "misses": misses,
        "hit_at_1": round(hit1 / evaluated, 4) if evaluated else 0.0,
        "hit_at_3": round(hit3 / evaluated, 4) if evaluated else 0.0,
    }
    print(f"Retrieval Hit@1={res['hit_at_1']} Hit@3={res['hit_at_3']} Misses={misses}")
    return res


def eval_seeded_faults() -> dict[str, Any]:
    """Run deterministic fault checks on a clean baseline board vs 3 seeded faults."""
    clean_board = {
        "components": [
            {"ref": "U1", "value": "DRV8871", "lib_id": "Driver_Motor:DRV8871", "nets": ["VIN_5V", "GND"], "pos": [10.0, 10.0]},
            {"ref": "C1", "value": "100nF", "lib_id": "Device:C", "nets": ["VIN_5V", "GND"], "pos": [12.0, 10.0]},
            {"ref": "M1", "value": "DC_Motor", "lib_id": "Motor:Motor_DC", "nets": ["OUT1", "OUT2"], "pos": [30.0, 10.0]},
            {"ref": "D1", "value": "SS34", "lib_id": "Device:D_Schottky", "nets": ["OUT1", "VIN_5V"], "pos": [28.0, 12.0]},
            {"ref": "F1", "value": "5A_Fuse", "lib_id": "Device:Fuse", "nets": ["VIN_5V"], "pos": [2.0, 10.0]},
            {"ref": "D2", "value": "SMBJ5.0A", "lib_id": "Device:D_TVS", "nets": ["VIN_5V", "GND"], "pos": [4.0, 10.0]},
        ],
        "nets": ["VIN_5V", "GND", "OUT1", "OUT2"],
        "traces": [{"net": "VIN_5V", "width_mm": 2.5, "layer": "F.Cu", "length_mm": 15.0}],
        "zones": [{"net": "GND", "layer": "B.Cu"}, {"net": "VIN_5V", "layer": "F.Cu"}],
    }
    clean_faults = faults.run_deterministic_fault_checks(clean_board, assumed_current_a=5.0, copper_oz=1.0)
    seeded = {
        "components": [c for c in clean_board["components"] if not (c["ref"].startswith("C") or c["ref"] == "D1")],
        "nets": clean_board["nets"],
        "traces": [{"net": "VIN_5V", "width_mm": 0.1, "layer": "F.Cu", "length_mm": 15.0}],
        "zones": clean_board["zones"],
    }
    det_faults = faults.run_deterministic_fault_checks(seeded, assumed_current_a=5.0, copper_oz=1.0)
    joined = [f"{f.get('issue', '')} {f.get('evidence', '')}".lower() for f in det_faults]
    checks = {
        "narrow_trace_VIN_5V": any("0.1" in t or "trace" in t or "ipc" in t or "vin_5v" in t for t in joined),
        "missing_decoupling_caps": any("decoupling" in t or "capacitor" in t for t in joined),
        "missing_flyback_diode": any("flyback" in t or "snubber" in t or "induct" in t for t in joined),
    }
    detected = [k for k, ok in checks.items() if ok]
    return {"detected_rules": [f.get("issue", "") for f in det_faults], "seeded_checks": checks, "detection_rate": round(len(detected) / 3, 4), "clean_false_alarms": len(clean_faults)}


def _score_report(res: dict[str, Any], use_rag: bool) -> dict[str, Any]:
    """Compute validity, citation, inference, latency, and numeric-support metrics."""
    md = str(res.get("report_markdown", ""))
    invalid = "Partial report generated after validation/API fallback" in md
    passages_by_tag = {str(p.get("tag", "")).lstrip("S"): re.sub(r"\s+", "", str(p.get("text", ""))).lower() for p in res.get("passages", [])}
    inline_lines, in_sources, total_claims, supported_claims = 0, False, 0, 0
    for line in md.splitlines():
        if re.match(r"^\s*#+\s*sources\b", line, re.I):
            in_sources = True; continue
        if in_sources and line.lstrip().startswith("#"):
            in_sources = False
        if in_sources:
            continue
        tags = _CITE_RE.findall(line)
        if tags:
            inline_lines += 1
            if use_rag:
                cited_blob = " ".join(passages_by_tag.get(t, "") for t in tags)
                for num in _NUM_UNIT_RE.findall(line):
                    total_claims += 1
                    if re.sub(r"\s+", "", num).lower() in cited_blob:
                        supported_claims += 1
    support_rate = round(supported_claims / total_claims, 4) if (use_rag and total_claims) else None
    return {
        "invalid": invalid, "inline_citations": inline_lines,
        "not_determined_count": len(re.findall(r"not determined", md, re.I)),
        "inference_count": len(re.findall(r"\bINFERENCE\b", md)),
        "latency_sec": float(res.get("latency_sec", 0.0)), "numeric_claims": total_claims,
        "numeric_support_rate": support_rate, "unsupported_claim_rate": round(1.0 - support_rate, 4) if support_rate is not None else None,
    }


def eval_e2e(boards: list[dict[str, Any]]) -> dict[str, Any]:
    """Run RAG ON vs RAG OFF end-to-end evaluation across N_E2E boards."""
    runs: list[dict[str, Any]] = []
    for idx, b in enumerate(boards[:N_E2E]):
        prompt = f"Analyze {b.get('name', 'board')}: {b.get('description', '')}".strip()
        for use_rag in (True, False):
            if runs:
                time.sleep(SLEEP_S)
            res = graph.analyze_pcb(b["_sch_path"], prompt, use_rag=use_rag)
            metrics = _score_report(res, use_rag=use_rag)
            metrics.update({"board": b.get("name", f"board_{idx}"), "use_rag": use_rag})
            runs.append(metrics)
    summary = {}
    for flag, key in ((True, "rag_on"), (False, "rag_off")):
        valid = [r for r in runs if r["use_rag"] == flag and not r["invalid"]]
        n = max(len(valid), 1)
        sup_vals = [r["numeric_support_rate"] for r in valid if r["numeric_support_rate"] is not None]
        summary[key] = {
            "valid_runs": len(valid), "invalid_runs": sum(1 for r in runs if r["use_rag"] == flag and r["invalid"]),
            "avg_inline_citations": round(sum(r["inline_citations"] for r in valid) / n, 2),
            "avg_not_determined": round(sum(r["not_determined_count"] for r in valid) / n, 2),
            "avg_inference": round(sum(r["inference_count"] for r in valid) / n, 2),
            "avg_latency_sec": round(sum(r["latency_sec"] for r in valid) / n, 2),
            "avg_numeric_support_rate": round(sum(sup_vals) / len(sup_vals), 4) if sup_vals else None,
            "avg_unsupported_claim_rate": round(1.0 - sum(sup_vals) / len(sup_vals), 4) if sup_vals else None,
        }
    return {"runs": runs, "summary": summary}


def eval_yolo() -> dict[str, Any]:
    """Run Ultralytics validation if data.yaml and weights exist; otherwise skip."""
    if not YOLO_DATA_YAML.exists() or not YOLO_WEIGHTS.exists():
        print(f"YOLO val skipped (missing {YOLO_DATA_YAML} or {YOLO_WEIGHTS})")
        return {"status": "skipped", "reason": f"Missing {YOLO_DATA_YAML if not YOLO_DATA_YAML.exists() else YOLO_WEIGHTS}"}
    from ultralytics import YOLO
    metrics = YOLO(str(YOLO_WEIGHTS)).val(data=str(YOLO_DATA_YAML), verbose=False)
    return {"status": "ok", "mAP50": round(float(metrics.box.map50), 4), "mAP50_95": round(float(metrics.box.map), 4)}


def write_results_md(res: dict[str, Any]) -> None:
    """Render all evaluation tables and limitations to BASE/results.md."""
    p, r, f = res.get("parser_recall", {}), res.get("retrieval", {}), res.get("seeded_faults", {})
    e2e, y = res.get("e2e", {}).get("summary", {}), res.get("yolo", {})
    on, off = e2e.get("rag_on", {}), e2e.get("rag_off", {})
    lines = [
        f"# PCB-RAG Evaluation Results\n\n**Run Date:** {res.get('run_date', '')}\n",
        "## 1. Parser Recall\n| Boards | Mean Precision | Mean Recall | Mean F1 |\n|---:|---:|---:|---:|",
        f"| {p.get('n_boards', 'ERR')} | {p.get('mean_precision', 'ERR')} | {p.get('mean_recall', 'ERR')} | {p.get('mean_f1', 'ERR')} |\n",
        "## 2. Retrieval Hit@3\n| Evaluated Parts | Skipped Parts | Hit@1 | Hit@3 | Misses |\n|---:|---:|---:|---:|---|",
        f"| {r.get('evaluated', 'ERR')} | {r.get('skipped_count', 'ERR')} | {r.get('hit_at_1', 'ERR')} | {r.get('hit_at_3', 'ERR')} | {', '.join(r.get('misses', [])) or 'None'} |\n",
        "## 3. Seeded-Fault Test\n| Detection Rate | Narrow Trace (VIN_5V) | Missing Decoupling | Missing Flyback | Clean False Alarms |\n|---:|---|---|---|---:|",
        f"| {f.get('detection_rate', 'ERR')} | {f.get('seeded_checks', {}).get('narrow_trace_VIN_5V')} | {f.get('seeded_checks', {}).get('missing_decoupling_caps')} | {f.get('seeded_checks', {}).get('missing_flyback_diode')} | {f.get('clean_false_alarms', 'ERR')} |\n",
        "## 4. End-to-End RAG ON vs OFF\n| Mode | Valid / Invalid | Avg Inline `[S#]` | Avg `not determined` | Avg `INFERENCE` | Avg Latency (s) | Numeric Support | Unsupported Rate |\n|---|---|---:|---:|---:|---:|---:|---:|",
        f"| RAG ON | {on.get('valid_runs', 0)} / {on.get('invalid_runs', 0)} | {on.get('avg_inline_citations')} | {on.get('avg_not_determined')} | {on.get('avg_inference')} | {on.get('avg_latency_sec')} | {on.get('avg_numeric_support_rate')} | {on.get('avg_unsupported_claim_rate')} |",
        f"| RAG OFF | {off.get('valid_runs', 0)} / {off.get('invalid_runs', 0)} | {off.get('avg_inline_citations')} | {off.get('avg_not_determined')} | {off.get('avg_inference')} | {off.get('avg_latency_sec')} | N/A | N/A |\n",
        "## 5. YOLO Validation\n| Status | mAP50 | mAP50-95 |\n|---|---:|---:|",
        f"| {y.get('status', 'ERR')} | {y.get('mAP50', 'N/A')} | {y.get('mAP50_95', 'N/A')} |\n",
        "## Limitations",
    ]
    lims = [f"- Section `{k}` failed: {v['error']}" for k, v in res.items() if isinstance(v, dict) and "error" in v]
    if r.get("skipped_parts"):
        lims.append(f"- Skipped KB parts without matching PDF in `{KB_DIR}`: {', '.join(r['skipped_parts'])}")
    if r.get("misses"):
        lims.append(f"- Retrieval Hit@3 misses: {', '.join(r['misses'])}")
    if y.get("status") == "skipped":
        lims.append(f"- YOLO validation skipped: {y.get('reason')}")
    for run in res.get("e2e", {}).get("runs", []):
        if run.get("invalid"):
            lims.append(f"- Invalid E2E run excluded from averages: `{run['board']}` (use_rag={run['use_rag']})")
    lines.extend(lims or ["- None recorded."])
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> dict[str, Any]:
    """Execute all evaluation stages safely and write eval_results.json + results.md."""
    results: dict[str, Any] = {"run_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    boards: list[dict[str, Any]] = []
    try:
        boards = _load_boards()
    except Exception as exc:
        results["board_load"] = {"error": str(exc)}
    _save_partial(results)

    for key, fn in [
        ("parser_recall", lambda: eval_parser_recall(boards)),
        ("retrieval", eval_retrieval_hit3),
        ("seeded_faults", eval_seeded_faults),
        ("e2e", lambda: eval_e2e(boards)),
        ("yolo", eval_yolo),
    ]:
        try:
            results[key] = fn()
        except Exception as exc:
            print(f"[{key}] failed: {exc}")
            results[key] = {"error": str(exc)}
        _save_partial(results)

    write_results_md(results)
    print(f"Saved {EVAL_RESULTS_JSON} and {RESULTS_MD}")
    return results


if __name__ == "__main__":
    main()
