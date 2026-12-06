"""KiCad schematic (.kicad_sch), PCB (.kicad_pcb), and ZIP archive parser."""

from __future__ import annotations

import math
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from kiutils.board import Board
from kiutils.schematic import Schematic

_MAX_ZIP_BYTES = 50 * 1024 * 1024


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Extract .kicad_sch and .kicad_pcb files safely, blocking Zip-Slip paths."""
    extracted: list[Path] = []
    dest_root = dest_dir.resolve()
    total_size = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            total_size += info.file_size
            if total_size > _MAX_ZIP_BYTES:
                raise ValueError("ZIP archive exceeds 50 MB uncompressed safety limit.")
            target = (dest_root / info.filename).resolve()
            if not str(target).startswith(str(dest_root)):
                raise ValueError(f"Blocked unsafe ZIP path: {info.filename}")
            if target.suffix.lower() in {".kicad_sch", ".kicad_pcb"}:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                extracted.append(target)
    return extracted


def _extract_props(props: Any) -> dict[str, str]:
    """Normalize kiutils properties (dict or list of Property) into a lowercase-keyed map."""
    out: dict[str, str] = {}
    if isinstance(props, dict):
        for k, v in props.items():
            out[str(k).strip().lower()] = str(v).strip()
    elif isinstance(props, list):
        for p in props:
            k = getattr(p, "key", None)
            v = getattr(p, "value", "")
            if k:
                out[str(k).strip().lower()] = str(v).strip()
    return out


def _extract_lib_id(obj: Any) -> str:
    """Return full KiCad library id (e.g. 'Device:R') from a kiutils symbol or footprint."""
    lib_id = getattr(obj, "libId", "") or getattr(obj, "lib_id", "") or ""
    if lib_id:
        return str(lib_id).strip()
    nick = str(getattr(obj, "libraryNickname", "") or "").strip()
    entry = str(getattr(obj, "entryName", "") or "").strip()
    if nick and entry:
        return f"{nick}:{entry}"
    return entry or nick


def _parse_kicad_sch(path: Path) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Parse a .kicad_sch file into components (with lib_id), net names, and warnings."""
    components: list[dict[str, Any]] = []
    nets: set[str] = set()
    warnings: list[str] = []
    try:
        sch = Schematic.from_file(str(path))
    except Exception as exc:
        warnings.append(f"kiutils schematic parse failed ({path.name}): {exc}")
        return _regex_fallback_sch(path, warnings)

    for sym in getattr(sch, "schematicSymbols", []) or []:
        props = _extract_props(getattr(sym, "properties", []))
        ref = props.get("reference", "") or getattr(sym, "entryName", "")
        if ref.startswith("#"):
            continue
        pos_obj = getattr(sym, "position", None)
        pos = [round(float(getattr(pos_obj, "X", 0.0) or 0.0), 2), round(float(getattr(pos_obj, "Y", 0.0) or 0.0), 2)]
        components.append({
            "ref": ref,
            "value": props.get("value", ""),
            "footprint": props.get("footprint", ""),
            "mpn": props.get("mpn", "") or props.get("manufacturer_part_number", ""),
            "lib_id": _extract_lib_id(sym),
            "pos": pos,
            "nets": [],
            "source": "kicad_sch",
        })
    for lbl in (getattr(sch, "labels", []) or []) + (getattr(sch, "globalLabels", []) or []):
        text = str(getattr(lbl, "text", "") or "").strip()
        if text:
            nets.add(text)
    return components, sorted(nets), warnings


def _regex_fallback_sch(path: Path, warnings: list[str]) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Lightweight S-expression fallback to recover lib_id/ref/value if kiutils errors."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    components: list[dict[str, Any]] = []
    blocks = re.findall(r'\(symbol\s+\(lib_id\s+"([^"]+)"\).*?(?=\n\s*\(symbol\s+\(lib_id|\Z)', text, flags=re.DOTALL)
    for m in re.finditer(r'\(symbol\s+\(lib_id\s+"([^"]+)"\)(.*?)(?=\n\s*\(symbol\s+\(lib_id|\Z)', text, flags=re.DOTALL):
        lib_id, body = m.group(1), m.group(2)
        ref_m = re.search(r'\(property\s+"Reference"\s+"([^"]+)"', body)
        val_m = re.search(r'\(property\s+"Value"\s+"([^"]+)"', body)
        fp_m = re.search(r'\(property\s+"Footprint"\s+"([^"]+)"', body)
        ref = ref_m.group(1) if ref_m else ""
        if ref and not ref.startswith("#"):
            components.append({
                "ref": ref, "value": val_m.group(1) if val_m else "",
                "footprint": fp_m.group(1) if fp_m else "", "mpn": "",
                "lib_id": lib_id, "pos": [0.0, 0.0], "nets": [], "source": "kicad_sch",
            })
    _ = blocks
    return components, [], warnings


def _parse_kicad_pcb(path: Path) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Parse a .kicad_pcb file into components, nets, traces, zones, and warnings."""
    components, traces, zones, warnings = [], [], [], []
    nets: set[str] = set()
    try:
        board = Board.from_file(str(path))
    except Exception as exc:
        return [], [], [], [], [f"kiutils PCB parse failed ({path.name}): {exc}"]

    for net_obj in getattr(board, "nets", []) or []:
        name = str(getattr(net_obj, "name", "") or "").strip()
        if name:
            nets.add(name)

    for fp in getattr(board, "footprints", []) or []:
        props = _extract_props(getattr(fp, "properties", {}))
        ref = props.get("reference", "")
        fp_nets = sorted({str(getattr(getattr(pad, "net", None), "name", "") or "").strip() for pad in getattr(fp, "pads", []) or []} - {""})
        pos_obj = getattr(fp, "position", None)
        pos = [round(float(getattr(pos_obj, "X", 0.0) or 0.0), 2), round(float(getattr(pos_obj, "Y", 0.0) or 0.0), 2)]
        fp_id = _extract_lib_id(fp)
        components.append({
            "ref": ref,
            "value": props.get("value", ""),
            "footprint": fp_id,
            "mpn": props.get("mpn", "") or props.get("manufacturer_part_number", ""),
            "lib_id": fp_id,
            "pos": pos,
            "nets": fp_nets,
            "source": "kicad_pcb",
        })

    for item in getattr(board, "traceItems", []) or []:
        if hasattr(item, "start") and hasattr(item, "end") and hasattr(item, "width"):
            s, e = item.start, item.end
            length_mm = round(math.hypot(float(e.X) - float(s.X), float(e.Y) - float(s.Y)), 3)
            net_name = str(getattr(getattr(item, "net", None), "name", "") or "").strip()
            traces.append({"net": net_name, "width_mm": float(item.width), "layer": str(getattr(item, "layer", "")), "length_mm": length_mm})

    for z in getattr(board, "zones", []) or []:
        net_name = str(getattr(z, "netName", "") or "").strip()
        zones.append({"net": net_name, "layer": str(getattr(z, "layers", getattr(z, "layer", "")))})

    return components, sorted(nets), traces, zones, warnings


def ingest_kicad(input_path: str | Path) -> dict[str, Any]:
    """Ingest a .kicad_sch, .kicad_pcb, or .zip archive and return normalized circuit data."""
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"KiCad input not found: {p}")

    ext = p.suffix.lower()
    if ext not in {".kicad_sch", ".kicad_pcb", ".zip"}:
        raise ValueError(f"Unsupported KiCad extension '{ext}'. Expected .kicad_sch, .kicad_pcb, or .zip")

    merged: dict[str, dict[str, Any]] = {}
    all_nets, traces, zones, warnings = set(), [], [], []

    with tempfile.TemporaryDirectory() as tmpdir:
        files = _safe_extract_zip(p, Path(tmpdir)) if ext == ".zip" else [p]
        if not files:
            warnings.append("No .kicad_sch or .kicad_pcb files found inside archive.")
        for f in sorted(files, key=lambda x: 0 if x.suffix.lower() == ".kicad_sch" else 1):
            if f.suffix.lower() == ".kicad_sch":
                comps, nets, warns = _parse_kicad_sch(f)
            else:
                comps, nets, t_list, z_list, warns = _parse_kicad_pcb(f)
                traces.extend(t_list)
                zones.extend(z_list)
            all_nets.update(nets)
            warnings.extend(warns)
            for idx, c in enumerate(comps):
                key = c["ref"] or f"ANON_{f.name}_{idx}"
                if key not in merged:
                    merged[key] = c
                else:
                    prev = merged[key]
                    prev["footprint"] = c["footprint"] or prev["footprint"]
                    prev["pos"] = c["pos"] if any(c["pos"]) else prev["pos"]
                    prev["nets"] = sorted(set(prev["nets"]) | set(c["nets"]))
                    prev["lib_id"] = prev["lib_id"] or c["lib_id"]
                    prev["mpn"] = prev["mpn"] or c["mpn"]

    components = list(merged.values())
    summary = (
        f"KiCad parsed {len(components)} components, {len(all_nets)} nets, "
        f"{len(traces)} trace segments, {len(zones)} copper zones."
    )
    return {"components": components, "nets": sorted(all_nets), "traces": traces, "zones": zones, "warnings": warnings, "summary_text": summary}
