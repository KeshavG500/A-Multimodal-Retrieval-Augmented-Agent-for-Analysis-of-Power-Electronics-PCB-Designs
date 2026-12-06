"""Deterministic power-electronics fault rules (IPC-2221, decoupling, protection) + LLM inference."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from schema import FaultItem
from vision import call_gemini

POWER_NET_RE = re.compile(r"(?:^|[^A-Z0-9])(VIN|VBUS|VCC|VDD|PVIN|VBAT|HV|SW|VOUT|\+\d+V\d*|GND|PGND)(?:$|[^A-Z0-9])", re.I)
HV_NET_RE = re.compile(r"(?:HV|MAINS|AC_[LN]|(?:[5-9]\d|[1-9]\d{2,})V)", re.I)


def ipc2221_max_current(
    width_mm: float,
    copper_oz: float = 1.0,
    temp_rise_c: float = 10.0,
    internal: bool = False,
) -> float:
    """Compute IPC-2221 trace ampacity: I = k * dT^0.44 * A^0.725 (A in mil^2)."""
    if width_mm <= 0 or copper_oz <= 0 or temp_rise_c <= 0:
        return 0.0
    width_mil = width_mm / 0.0254
    area_mil2 = width_mil * (copper_oz * 1.378)
    k = 0.024 if internal else 0.048
    return k * (temp_rise_c ** 0.44) * (area_mil2 ** 0.725)


def _has_coordinates(components: list[dict[str, Any]]) -> bool:
    """Return True when components carry distinct layout XY coordinates."""
    coords = {(round(float(c.get("x_mm", 0.0)), 2), round(float(c.get("y_mm", 0.0)), 2)) for c in components}
    return len(coords) > 1


def _text_blob(c: dict[str, Any]) -> str:
    """Combine component metadata into one searchable uppercase string."""
    return f"{c.get('ref', '')} {c.get('value', '')} {c.get('part_number', '')} {c.get('package', '')}".upper()


def run_deterministic_fault_checks(
    kicad_data: dict[str, Any] | None,
    assumed_current_a: float | None = None,
    copper_oz: float = 1.0,
) -> list[dict[str, Any]]:
    """Run deterministic power-electronics PCB/schematic checks before LLM reasoning."""
    if not kicad_data or not kicad_data.get("components"):
        return []

    comps: list[dict[str, Any]] = kicad_data.get("components", [])
    nets: list[str] = kicad_data.get("nets", [])
    traces: list[dict[str, Any]] = kicad_data.get("traces", [])
    zones: list[dict[str, Any]] = kicad_data.get("zones", [])
    findings: list[dict[str, Any]] = []

    # 1. IPC-2221 trace width vs current & narrow power nets / missing copper pour
    power_traces = [t for t in traces if POWER_NET_RE.search(str(t.get("net", "")))]
    for t in power_traces:
        w_mm = float(t.get("width_mm", 0.0))
        internal = str(t.get("layer", "F.Cu")) not in {"F.Cu", "B.Cu"}
        i_max = ipc2221_max_current(w_mm, copper_oz=copper_oz, internal=internal)
        too_narrow = w_mm < 0.4 or (assumed_current_a is not None and i_max < assumed_current_a)
        if too_narrow:
            findings.append({
                "category": "rule", "severity": "high",
                "issue": f"Narrow power trace on net '{t['net']}' ({w_mm:.3f} mm, IPC-2221 max ~{i_max:.2f} A at 10C rise, {copper_oz} oz)",
                "evidence": f"KiCad trace on {t.get('layer', 'F.Cu')}: width={w_mm:.3f} mm, I_max={i_max:.2f} A",
                "confidence": 0.92,
                "suggested_fix": f"Widen '{t['net']}' trace (>= 0.8-2.0 mm depending on RMS current) or use a copper pour.",
            })
            break  # Report worst/first power trace rule violation cleanly

    if traces and not zones:
        findings.append({
            "category": "rule", "severity": "medium",
            "issue": "No copper pour / zone found in PCB layout for power or ground return",
            "evidence": f"{len(traces)} routed trace segments found, 0 copper zones defined.",
            "confidence": 0.90,
            "suggested_fix": "Add a solid GND copper pour and power planes/polygons for low impedance and thermal spreading.",
        })

    # 2. IC supply pins without a nearby decoupling capacitor
    ics = [c for c in comps if re.match(r"^(?:U|IC)\d+", str(c.get("ref", "")), re.I)]
    caps = [c for c in comps if re.match(r"^C\d+", str(c.get("ref", "")), re.I)]
    if ics and _has_coordinates(comps):
        for ic in ics:
            ix, iy = float(ic.get("x_mm", 0.0)), float(ic.get("y_mm", 0.0))
            near = [c for c in caps if math.hypot(float(c.get("x_mm", 0.0)) - ix, float(c.get("y_mm", 0.0)) - iy) <= 15.0]
            if not near:
                findings.append({
                    "category": "rule", "severity": "high",
                    "issue": f"IC {ic['ref']} ({ic.get('value', '')}) has no decoupling capacitor within 15 mm",
                    "evidence": f"Nearest C* component to {ic['ref']} at ({ix:.1f}, {iy:.1f}) mm exceeds 15 mm.",
                    "confidence": 0.85,
                    "suggested_fix": f"Place a 100 nF ceramic decoupling capacitor within 3-5 mm of {ic['ref']} supply pins.",
                })
    elif ics and not caps:
        findings.append({
            "category": "rule", "severity": "high",
            "issue": "IC(s) present without any decoupling capacitors in BOM/schematic",
            "evidence": f"Found {len(ics)} IC(s) ({', '.join(c['ref'] for c in ics[:5])}) and 0 capacitors.",
            "confidence": 0.90,
            "suggested_fix": "Add 100 nF local bypass capacitors across each IC VCC/GND pin pair.",
        })

    # 3. Half-bridge / gate-driver stages without gate resistors or bootstrap parts
    blobs = [_text_blob(c) for c in comps]
    net_blob = " ".join(nets).upper()
    has_driver = any(k in " ".join(blobs) + " " + net_blob for k in ("DRV", "IR21", "UCC2", "LM51", "GATE", "HALF_BRIDGE", "HO", "LO"))
    resistors = [c for c in comps if re.match(r"^R\d+", str(c.get("ref", "")), re.I)]
    if has_driver and (not resistors or ("BOOT" not in net_blob and "BST" not in net_blob and not caps)):
        findings.append({
            "category": "rule", "severity": "high",
            "issue": "Gate-driver / half-bridge stage may lack gate resistors or bootstrap components",
            "evidence": f"Driver/gate signals detected; resistors={len(resistors)}, bootstrap nets={'BOOT' in net_blob or 'BST' in net_blob}.",
            "confidence": 0.78,
            "suggested_fix": "Verify series gate resistors (2-22 Ohm) on HO/LO and a bootstrap diode + capacitor on BST/HB.",
        })

    # 4. Inductive load switching without flyback diode or snubber
    inductive = [c for c in comps if re.match(r"^(?:L|K|M)\d+", str(c.get("ref", "")), re.I) or any(w in _text_blob(c) for w in ("MOTOR", "RELAY", "COIL", "SOLENOID"))]
    diodes = [c for c in comps if re.match(r"^(?:D|DZ)\d+", str(c.get("ref", "")), re.I)]
    fets = [c for c in comps if re.match(r"^Q\d+", str(c.get("ref", "")), re.I)]
    if inductive and not diodes and len(fets) < 2:
        findings.append({
            "category": "rule", "severity": "high",
            "issue": "Inductive load/switching stage without a visible flyback diode or RC snubber",
            "evidence": f"Inductive parts ({', '.join(c['ref'] for c in inductive[:4])}) found with 0 diodes and <2 synchronous FETs.",
            "confidence": 0.80,
            "suggested_fix": "Add an ultrafast/Schottky freewheeling diode or RC snubber across the inductive load/switch node.",
        })

    # 5. Missing input protection (fuse, TVS, reverse-polarity) on power inputs
    has_pwr_in = any(POWER_NET_RE.search(n) for n in nets) or any(re.match(r"^(?:J|P|CON)\d+", str(c.get("ref", "")), re.I) for c in comps)
    has_fuse = any(re.match(r"^(?:F|PTC)\d*", str(c.get("ref", "")), re.I) or "FUSE" in b for c, b in zip(comps, blobs))
    has_tvs = any("TVS" in b or "SMAJ" in b or "SMBJ" in b for b in blobs)
    if has_pwr_in and not (has_fuse or has_tvs or diodes):
        findings.append({
            "category": "rule", "severity": "medium",
            "issue": "No fuse, TVS diode, or reverse-polarity protection detected on power input",
            "evidence": "Power input nets/connectors present with no F*/PTC fuse, TVS, or blocking diode in component list.",
            "confidence": 0.82,
            "suggested_fix": "Add an input fuse/PTC, transient TVS clamp, and reverse-polarity diode or P-FET.",
        })

    # 7. High-voltage nets flagged for human clearance review
    hv_nets = [n for n in nets if HV_NET_RE.search(n)]
    if hv_nets:
        findings.append({
            "category": "inference", "severity": "high",
            "issue": f"INFERENCE: High-voltage net(s) ({', '.join(hv_nets[:5])}) require manual creepage/clearance review",
            "evidence": f"Net names match >=48V/HV pattern ({', '.join(hv_nets[:5])}); IPC-2221 spacing not verified by DRC.",
            "confidence": 0.85,
            "suggested_fix": "Run KiCad DRC with HV netclass clearance rules (IPC-2221B) and verify creepage slots.",
        })

    return findings


def analyze_faults(
    kicad_data: dict[str, Any] | None,
    vision_data: dict[str, Any] | None = None,
    retrieved_passages: list[dict[str, Any]] | None = None,
    use_llm: bool = True,
) -> list[dict[str, Any]]:
    """Combine deterministic PCB rules, YOLO defects, and optional Gemini risk inference."""
    results = run_deterministic_fault_checks(kicad_data)

    # Append visual defects from YOLO detector (if any)
    for det in (vision_data or {}).get("yolo", {}).get("detections", []):
        label = str(det.get("label", "defect"))
        if any(k in label.lower() for k in ("short", "open", "hole", "spur", "bite", "copper", "defect")):
            results.append({
                "category": "defect", "severity": "high",
                "issue": f"Visual PCB defect detected: {label}",
                "evidence": f"YOLO bbox={det.get('bbox_xyxy')} conf={det.get('confidence')}",
                "confidence": float(det.get("confidence", 0.5)),
                "suggested_fix": "Inspect the flagged region under magnification and verify Gerber/AOI rules.",
            })

    if use_llm:
        passages_txt = "\n".join(f"[{p['tag']}] {p['text'][:350]}" for p in (retrieved_passages or [])[:5])
        prompt = (
            "Given deterministic findings, visual observations, and datasheet snippets, return JSON list of up to 3 "
            "additional operational risks ONLY (category='inference'). Keys per item: "
            "category, severity (low|medium|high|critical), issue (prefix 'INFERENCE: '), evidence, confidence (0-1), suggested_fix.\n"
            f"Deterministic: {json.dumps(results[:6])}\n"
            f"Vision: {json.dumps((vision_data or {}).get('vision', {}))[:1500]}\n"
            f"Passages:\n{passages_txt}"
        )
        try:
            raw = call_gemini(prompt, response_mime_type="application/json")
            inferred = json.loads(raw)
            if isinstance(inferred, list):
                for item in inferred[:3]:
                    item["category"] = "inference"
                    results.append(FaultItem.model_validate(item).model_dump())
        except Exception:
            pass  # Deterministic + defect results remain intact if LLM inference fails

    return [FaultItem.model_validate(r).model_dump() for r in results]
