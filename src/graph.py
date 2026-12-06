"""LangGraph orchestration for the PCB-RAG multimodal analysis pipeline."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

import config
from faults import analyze_faults
from kb_build import query_knowledge_base
from kicad_ingest import ingest_kicad
from schema import UNKNOWN_SPEC, ElectricalSpecs, PCBAnalysisReport
from vision import analyze_image, analyze_pdf, call_gemini

_CITE_RE = re.compile(r"\[S\d+\]")
_ELEC_FIELDS = ("input_voltage", "output_voltage", "max_current", "switching_freq", "power_rating")
_GENERIC_REF_RE = re.compile(r"^(?:RN|R|C|L|FB|J|P|CN|CON|TP|MH|H|BT|BAT|SPK|LS|LED|SW|Y|X|FID)\d*$", re.I)
_TARGET_REF_RE = re.compile(r"^(?:U|IC|Q|M|D|VR|REG)\d*$", re.I)
_GENERIC_WORD_RE = re.compile(r"\b(?:speaker|buzzer|battery|coin[_ ]?cell|connector|conn|header|pin[_ ]?header|test[_ ]?point|mounting[_ ]?hole|jumper|led|resistor|capacitor|inductor|r|c|l)\b", re.I)
_PASSIVE_VAL_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:ohm|kohm|mohm|k|m|meg|r|pf|nf|uf|µf|mf|f|nh|uh|µh|mh|h)\b", re.I)
_TARGET_WORD_RE = re.compile(r"(?:ic|regulator|ldo|buck|boost|driver|mosfet|fet|transistor|diode|schottky|zener|tvs|expander|controller|converter|opamp|soic|tssop|msop|qfn|dfn|sot-223|sot-23|to-220|dpak|dip)", re.I)
_COMP_QUERY_SUFFIX = "absolute maximum ratings input voltage output current"
_SCHEMA_HINT = {
    "design_type": "str", "summary": "str with inline [S#]",
    "components": [{"ref": "U1", "value": "str", "part_number": "str", "package": "str", "key_specs": f"spec [S#] or '{UNKNOWN_SPEC}'", "source": "kicad [S#] or kicad"}],
    "electrical": {f: f"value [S#] or '{UNKNOWN_SPEC}'" for f in _ELEC_FIELDS} | {"notes": "str", "is_estimate": False},
    "faults": [{"category": "rule|defect|inference", "severity": "high|medium|low", "issue": "prefix 'INFERENCE: ' unless rule or [S#]", "evidence": "str", "confidence": 0.7, "suggested_fix": "str"}],
    "applications": ["str [S#]"], "confidence": 0.8, "sources": ["[S1] source p.page"], "unknowns": ["str"],
}


class AgentState(TypedDict, total=False):
    """Shared state passed across LangGraph nodes."""

    file_path: str; user_prompt: str; use_rag: bool; input_type: str
    kicad_data: dict[str, Any]; vision_data: dict[str, Any]
    resolved_components: list[dict[str, Any]]; queries: list[str]
    passages: list[dict[str, Any]]; faults: list[dict[str, Any]]
    report_dict: dict[str, Any]; report_markdown: str
    missing_citations: list[str]; loop_count: int; errors: list[str]


def _default_electrical(notes: str = "") -> ElectricalSpecs:
    """Return a valid ElectricalSpecs object populated with UNKNOWN_SPEC."""
    return ElectricalSpecs(input_voltage=UNKNOWN_SPEC, output_voltage=UNKNOWN_SPEC, max_current=UNKNOWN_SPEC, switching_freq=UNKNOWN_SPEC, power_rating=UNKNOWN_SPEC, notes=notes, is_estimate=False)


def _clean_part_number(raw: str) -> str:
    """Strip parenthetical/bracket notes and trailing punctuation from a part string."""
    cleaned = re.sub(r"\s+", " ", re.sub(r"[\(\[][^\)\]]*[\)\]]", "", raw or "")).strip(" \t\r\n,;-:")
    return "" if cleaned in {"~", "?", "N/A", "NA"} else cleaned


def _part_variants_regex(pn: str) -> re.Pattern[str]:
    """Build regex matching a part number or close family variants (e.g. L7805 <-> LM7805)."""
    core = pn.strip().upper()
    patterns = [re.escape(core)]
    base = re.split(r"[-_/]", core)[0]
    if len(base) >= 4 and re.search(r"\d", base):
        patterns.append(re.escape(base))
    fam = re.match(r"^[A-Z]+\d+", core)
    if fam and len(fam.group(0)) >= 4:
        patterns.append(re.escape(fam.group(0)))
    m_lin = re.match(r"^(?:LM|L|MC|UA|KA)(78\d{2}|79\d{2}|317|337|358|324|555)", core)
    if m_lin:
        patterns.append(rf"(?:LM|L|MC|UA|KA){re.escape(m_lin.group(1))}")
    elif re.match(r"^L\d{3,}[A-Z0-9]*$", core):
        patterns.append(rf"L[A-Z]?{re.escape(core[1:])}")
    elif re.match(r"^LM\d{3,}[A-Z0-9]*$", core):
        patterns.append(rf"LM?{re.escape(core[2:])}")
    return re.compile(rf"(?<![A-Z0-9])(?:{'|'.join(dict.fromkeys(patterns))})[A-Z0-9]*", re.I)


def _sanitize_report(report: PCBAnalysisReport, passages: list[dict[str, Any]]) -> PCBAnalysisReport:
    """Enforce valid [S#] tags, block cross-part citations, and prefix ungrounded faults with INFERENCE:."""
    by_tag = {p["tag"]: f"{p.get('source', '')} {p.get('text', '')}" for p in passages if p.get("tag")}
    valid = set(by_tag)

    def _filter_tags(text: str, pat: re.Pattern[str] | None = None) -> tuple[str, list[str]]:
        kept: list[str] = []
        def _repl(m: re.Match[str]) -> str:
            t = m.group(0)[1:-1]
            if t in valid and (pat is None or pat.search(by_tag[t])):
                if t not in kept:
                    kept.append(t)
                return m.group(0)
            return ""
        return re.sub(r"\s+", " ", _CITE_RE.sub(_repl, text or "")).strip(), kept

    for f in _ELEC_FIELDS:
        val, _ = _filter_tags(str(getattr(report.electrical, f, "")))
        setattr(report.electrical, f, val or UNKNOWN_SPEC)
    for comp in report.components:
        pn = _clean_part_number(comp.part_number or comp.value)
        pat = _part_variants_regex(pn) if pn and pn != UNKNOWN_SPEC and len(pn) >= 3 else None
        ks, ks_tags = _filter_tags(comp.key_specs, pat)
        comp.key_specs = ks if (ks and ks.lower() != UNKNOWN_SPEC.lower() and ks_tags) else UNKNOWN_SPEC
        src_clean, src_tags = _filter_tags(comp.source, pat)
        tags = ks_tags or src_tags
        base_src = src_clean or ("kicad" if "kicad" in comp.source.lower() else "vision")
        comp.source = f"{base_src} {' '.join(f'[{t}]' for t in tags)}".strip() if tags else base_src
    report.summary, _ = _filter_tags(report.summary)
    report.applications = [t if (tags or t.startswith("INFERENCE:")) else f"INFERENCE: {t}" for a in report.applications for t, tags in [_filter_tags(a)] if t]
    for flt in report.faults:
        flt.issue, i_tags = _filter_tags(flt.issue)
        flt.evidence, e_tags = _filter_tags(flt.evidence)
        if flt.category != "rule" and not (i_tags or e_tags):
            if not flt.issue.upper().startswith("INFERENCE:"):
                flt.issue = f"INFERENCE: {flt.issue}"
            flt.category = "inference"
    report.sources = [f"[{p['tag']}] {p['source']} p.{p['page']}" for p in passages]
    return report


def router_node(state: AgentState) -> dict[str, Any]:
    """Determine input modality from the uploaded file extension."""
    ext = Path(state.get("file_path", "")).suffix.lower()
    input_type = "pdf" if ext == ".pdf" else ("image" if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"} else "kicad")
    return {"input_type": input_type, "loop_count": state.get("loop_count", 0), "errors": state.get("errors", [])}


def _route_input(state: AgentState) -> str:
    """Conditional edge selector for parser/analyzer branch."""
    return {"kicad": "kicad_parser", "image": "image_analyzer", "pdf": "pdf_analyzer"}.get(state.get("input_type", "kicad"), "kicad_parser")


def kicad_parser_node(state: AgentState) -> dict[str, Any]:
    """Parse KiCad schematic/PCB or ZIP archive into structured circuit data."""
    path = state.get("file_path", "")
    if not path or not Path(path).exists():
        return {"kicad_data": {"components": [], "nets": [], "traces": [], "zones": [], "warnings": ["No valid KiCad file provided."], "summary_text": ""}}
    try:
        return {"kicad_data": ingest_kicad(path)}
    except Exception as exc:
        return {"kicad_data": {"components": [], "nets": [], "traces": [], "zones": [], "warnings": [str(exc)], "summary_text": ""}, "errors": state.get("errors", []) + [f"kicad_parser: {exc}"]}


def image_analyzer_node(state: AgentState) -> dict[str, Any]:
    """Run YOLO + Gemini vision analysis on a PCB or schematic image."""
    try:
        return {"vision_data": analyze_image(state["file_path"], state.get("user_prompt", ""))}
    except Exception as exc:
        return {"vision_data": {}, "errors": state.get("errors", []) + [f"image_analyzer: {exc}"]}


def pdf_analyzer_node(state: AgentState) -> dict[str, Any]:
    """Render PDF pages and run Gemini vision + text extraction."""
    try:
        return {"vision_data": analyze_pdf(state["file_path"], state.get("user_prompt", ""))}
    except Exception as exc:
        return {"vision_data": {}, "errors": state.get("errors", []) + [f"pdf_analyzer: {exc}"]}


def component_resolver_node(state: AgentState) -> dict[str, Any]:
    """Merge KiCad/vision components; never fall back to KiCad library names."""
    merged, seen = [], set()
    for comp in state.get("kicad_data", {}).get("components", []):
        ref = str(comp.get("ref", "") or "UNK"); seen.add(ref)
        pn = _clean_part_number(str(comp.get("mpn", ""))) or _clean_part_number(str(comp.get("value", ""))) or UNKNOWN_SPEC
        merged.append({"ref": ref, "value": str(comp.get("value", "")), "part_number": pn, "package": str(comp.get("footprint", UNKNOWN_SPEC)), "source": "kicad"})
    for comp in state.get("vision_data", {}).get("vision", {}).get("components", []):
        ref = str(comp.get("ref", "") or f"VIS_{len(merged) + 1}")
        if ref not in seen:
            pn = _clean_part_number(str(comp.get("part_number") or comp.get("value") or "")) or UNKNOWN_SPEC
            merged.append({"ref": ref, "value": str(comp.get("value", "")), "part_number": pn, "package": str(comp.get("package", UNKNOWN_SPEC)), "source": "vision"})
    return {"resolved_components": merged}


def query_planner_node(state: AgentState) -> dict[str, Any]:
    """Generate <=8 deduplicated queries: 1 general prompt query + active power-part queries."""
    lib_by_ref = {str(c.get("ref", "")): str(c.get("lib_id", "")) for c in state.get("kicad_data", {}).get("components", [])}
    design_hint = state.get("vision_data", {}).get("vision", {}).get("design_type", "power electronics PCB")
    general_q = (state.get("user_prompt", "") or "").strip() or f"{design_hint} power electronics analysis"
    candidates = [general_q]
    for c in state.get("resolved_components", []):
        ref, pn = str(c.get("ref", "")).strip(), _clean_part_number(str(c.get("part_number", "")))
        blob = f"{pn} {c.get('value', '')} {lib_by_ref.get(ref, '')} {c.get('package', '')}"
        if pn and pn != UNKNOWN_SPEC and len(pn) >= 2 and not (_GENERIC_REF_RE.match(ref) or _GENERIC_WORD_RE.search(blob) or _PASSIVE_VAL_RE.match(pn)):
            if _TARGET_REF_RE.match(ref) or _TARGET_WORD_RE.search(blob):
                candidates.append(f"{pn} {_COMP_QUERY_SUFFIX}")
    seen_q, queries = set(), []
    for q in candidates:
        if q.lower() not in seen_q:
            seen_q.add(q.lower()); queries.append(q)
        if len(queries) == 8:
            break
    return {"queries": queries}


def retriever_node(state: AgentState) -> dict[str, Any]:
    """Retrieve [S1]..[S5] passages and filter component queries to matching part datasheets."""
    if not state.get("use_rag", config.USE_RAG):
        return {"passages": []}
    comp_pns = {pn.lower(): pn for pn in (_clean_part_number(str(c.get("part_number", ""))) for c in state.get("resolved_components", [])) if pn and pn != UNKNOWN_SPEC}
    per_query_hits, errors = [], list(state.get("errors", []))
    for q in state.get("queries", []):
        q_low = q.lower().strip()
        target_pn = q[: -len(_COMP_QUERY_SUFFIX)].strip() if q_low.endswith(_COMP_QUERY_SUFFIX) else next((orig for low, orig in comp_pns.items() if q_low.startswith(low + " ")), "")
        try:
            hits = query_knowledge_base([q], top_k=40 if target_pn else config.TOP_K)
        except Exception as exc:
            errors.append(f"retriever ({q[:30]}): {exc}"); continue
        hits = [h for h in hits if not re.search(r"\.{8,}", str(h.get("text", "")))]
        if target_pn:
            pat = _part_variants_regex(target_pn)
            hits = [h for h in hits if pat.search(f"{h.get('source', '')} {h.get('text', '')}")]
        if hits:
            per_query_hits.append(hits)
    passages, seen_ids = [], set()
    for idx in range(max((len(h) for h in per_query_hits), default=0)):
        for group in per_query_hits:
            if idx < len(group):
                item = dict(group[idx])
                key = str(item.get("chunk_id") or f"{item.get('source')}:{item.get('page')}:{item.get('text', '')[:60]}")
                if key not in seen_ids:
                    seen_ids.add(key); item["tag"] = f"S{len(passages) + 1}"; passages.append(item)
                if len(passages) >= config.TOP_K:
                    return {"passages": passages, "errors": errors}
    return {"passages": passages, "errors": errors}


def fault_analyzer_node(state: AgentState) -> dict[str, Any]:
    """Run deterministic IPC-2221/topology checks plus LLM fault reasoning."""
    try:
        faults = analyze_faults(state.get("kicad_data", {}), state.get("vision_data"), state.get("passages"), use_llm=True)
    except Exception as exc:
        faults = []
        state.setdefault("errors", []).append(f"fault_analyzer: {exc}")
    return {"faults": faults}


def report_writer_node(state: AgentState) -> dict[str, Any]:
    """Synthesize a Pydantic-validated report with strict inline [S#] citations."""
    passages = state.get("passages", [])
    passages_txt = "\n".join(f"[{p['tag']}] ({p['source']} p.{p['page']}): {p['text']}" for p in passages) or "None (RAG disabled or empty)."
    missing_hint = f"\nFix missing citations on: {state.get('missing_citations', [])}" if state.get("missing_citations") else ""
    rules = (
        f"RULES: 1) Every factual spec, rating, limit, or application claim from a passage MUST carry an inline [S#] tag directly after the claim (e.g. 'Input voltage up to 35 V [S2]'). "
        f"2) In electrical specs and component key_specs/source, place [S#] next to each value (e.g. source='kicad [S2]'); if unsupported, set value to exact '{UNKNOWN_SPEC}' with NO tag. "
        f"3) Use ONLY tags in retrieved passages and NEVER cite a passage for a part it does not describe (e.g. never cite DS_l298.pdf for DRV8871 or TPS5430 for L7805). "
        f"4) Any fault/risk not from category='rule' or a cited passage [S#] MUST start with 'INFERENCE: '. 5) Keep sources list at end. Never invent ratings.{missing_hint}"
    )
    payload = {"user_prompt": state.get("user_prompt", ""), "components": state.get("resolved_components", [])[:40], "kicad_summary": state.get("kicad_data", {}).get("summary_text", ""), "vision_summary": state.get("vision_data", {}).get("summary_text", ""), "faults": state.get("faults", []), "passages": passages_txt, "schema": _SCHEMA_HINT}
    prompt = f"{rules}\nReturn ONLY valid JSON matching schema.\nInput:\n{json.dumps(payload, default=str)[:14000]}"
    try:
        raw = call_gemini(prompt, images=state.get("vision_data", {}).get("images", [])[:2], response_mime_type="application/json")
        data = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip())
        if not isinstance(data.get("electrical"), dict):
            data["electrical"] = _default_electrical().model_dump()
        if not data.get("faults") and state.get("faults"):
            data["faults"] = state["faults"]
        data.setdefault("confidence", 0.5)
        data["sources"] = [f"[{p['tag']}] {p['source']} p.{p['page']}" for p in passages]
        report = _sanitize_report(PCBAnalysisReport.model_validate(data), passages)
    except Exception as exc:
        report = _sanitize_report(PCBAnalysisReport(design_type=str(state.get("vision_data", {}).get("vision", {}).get("design_type", "Unknown Power Electronics PCB")), summary=f"Partial report generated after validation/API fallback ({exc}).", components=[], electrical=_default_electrical("Fallback report due to upstream API or schema error."), faults=state.get("faults", []), applications=[], confidence=0.2, sources=[], unknowns=[f"Report synthesis fallback: {exc}"]), passages)
    return {"report_dict": report.model_dump(), "report_markdown": report.to_markdown()}


def verifier_node(state: AgentState) -> dict[str, Any]:
    """Verify every electrical spec has an [S#] citation or unknown sentinel."""
    report = PCBAnalysisReport.model_validate(state["report_dict"])
    use_rag, elec = state.get("use_rag", config.USE_RAG), report.electrical.model_dump()
    missing = [f for f in _ELEC_FIELDS if str(elec.get(f, "")).strip() and str(elec.get(f, "")).strip().lower() != UNKNOWN_SPEC.lower() and not _CITE_RE.search(str(elec.get(f, "")))]
    loop_count = state.get("loop_count", 0)
    if missing and use_rag and loop_count < config.settings.max_verifier_loops:
        extra_q = [f"{report.design_type} {field.replace('_', ' ')} specification ratings" for field in missing]
        return {"missing_citations": missing, "queries": state.get("queries", []) + extra_q, "loop_count": loop_count + 1}
    if missing:
        for field in missing:
            setattr(report.electrical, field, UNKNOWN_SPEC)
        report.unknowns.append(f"Removed uncited specifications: {', '.join(missing)}")
    return {"missing_citations": [], "report_dict": report.model_dump(), "report_markdown": report.to_markdown()}


def _route_verify(state: AgentState) -> str:
    """Loop back to retriever at most max_verifier_loops times when citations are missing."""
    return "retriever" if state.get("missing_citations") and state.get("use_rag", config.USE_RAG) else "finish"


def build_graph():
    """Compile and return the PCB-RAG LangGraph workflow."""
    g = StateGraph(AgentState)
    for name, fn in [("router", router_node), ("kicad_parser", kicad_parser_node), ("image_analyzer", image_analyzer_node), ("pdf_analyzer", pdf_analyzer_node), ("component_resolver", component_resolver_node), ("query_planner", query_planner_node), ("retriever", retriever_node), ("fault_analyzer", fault_analyzer_node), ("report_writer", report_writer_node), ("verifier", verifier_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", _route_input, {"kicad_parser": "kicad_parser", "image_analyzer": "image_analyzer", "pdf_analyzer": "pdf_analyzer"})
    for src in ("kicad_parser", "image_analyzer", "pdf_analyzer"):
        g.add_edge(src, "component_resolver")
    g.add_edge("component_resolver", "query_planner")
    g.add_edge("query_planner", "retriever")
    g.add_edge("retriever", "fault_analyzer")
    g.add_edge("fault_analyzer", "report_writer")
    g.add_edge("report_writer", "verifier")
    g.add_conditional_edges("verifier", _route_verify, {"retriever": "retriever", "finish": END})
    return g.compile()


def analyze_pcb(file_path: str, user_prompt: str, use_rag: bool | None = None) -> dict[str, Any]:
    """Run the full PCB-RAG graph end-to-end and return final state with latency."""
    t0 = time.perf_counter()
    result = build_graph().invoke({"file_path": file_path, "user_prompt": user_prompt, "use_rag": config.USE_RAG if use_rag is None else use_rag})
    result["latency_sec"] = round(time.perf_counter() - t0, 2)
    return result
