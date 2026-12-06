"""Gradio web interface for the PCB-RAG multimodal analysis pipeline."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image, ImageDraw

import config
import graph


def _save_upload_to_temp(uploaded: Any) -> tuple[Path, Path]:
    """Copy a Gradio uploaded file into an isolated temp directory."""
    src = Path(uploaded if isinstance(uploaded, str) else getattr(uploaded, "name", str(uploaded)))
    if not src.exists():
        raise FileNotFoundError(f"Uploaded file not found: {src}")
    tmpdir = Path(tempfile.mkdtemp(prefix="pcbrag_"))
    dst = tmpdir / src.name
    shutil.copy2(src, dst)
    return tmpdir, dst


def _build_yolo_image(vision_data: dict[str, Any]) -> Image.Image | None:
    """Return YOLO-annotated image if provided or draw bounding boxes over the input image."""
    if not vision_data:
        return None
    if isinstance(vision_data.get("annotated_image"), Image.Image):
        return vision_data["annotated_image"]
    images = vision_data.get("images") or []
    detections = vision_data.get("yolo", {}).get("detections") or []
    if not images or not detections or not isinstance(images[0], Image.Image):
        return None
    annotated = images[0].copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    for det in detections:
        box = det.get("bbox_xyxy") or []
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        label = f"{det.get('label', 'part')} {float(det.get('confidence', 0.0)):.2f}"
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)
        draw.text((x1 + 2, max(0.0, y1 - 12)), label, fill="yellow")
    return annotated


def _format_faults(res: dict[str, Any]) -> list[list[Any]]:
    """Extract faults into rows for the Gradio Dataframe."""
    faults = (res.get("report_dict") or {}).get("faults") or res.get("faults") or []
    return [
        [
            f.get("category", ""),
            f.get("severity", ""),
            f.get("issue", ""),
            f.get("evidence", ""),
            f.get("confidence", ""),
            f.get("suggested_fix", ""),
        ]
        for f in faults
    ]


def _format_sources(res: dict[str, Any]) -> list[list[Any]]:
    """Extract retrieved passages (tag, source, score, text) for the Sources table."""
    passages = res.get("passages") or []
    rows: list[list[Any]] = []
    for p in passages:
        score = p.get("score", "")
        score_fmt = round(float(score), 4) if isinstance(score, (int, float)) else score
        rows.append([p.get("tag", ""), p.get("source", ""), score_fmt, p.get("text", "")])
    return rows


def run_analysis(uploaded_file: Any, user_prompt: str, use_rag: bool) -> tuple[str, list[list[Any]], list[list[Any]], Image.Image | None, str]:
    """Run PCB-RAG analysis on an uploaded file and return UI tab outputs safely."""
    if uploaded_file is None:
        return "Please upload a KiCad file (`.kicad_sch`, `.kicad_pcb`, `.zip`), PNG/JPG image, or PDF.", [], [], None, "**Latency:** 0.0 s | **Errors:** No file uploaded."

    tmpdir: Path | None = None
    try:
        tmpdir, temp_file = _save_upload_to_temp(uploaded_file)
        prompt = (user_prompt or "").strip() or "Analyze this power-electronics PCB design and identify potential faults."
        res = graph.analyze_pcb(str(temp_file), prompt, use_rag=bool(use_rag))

        report_md = res.get("report_markdown") or "No report generated."
        fault_rows = _format_faults(res)
        source_rows = _format_sources(res)
        yolo_img = _build_yolo_image(res.get("vision_data") or {})
        errors = res.get("errors") or []
        latency = res.get("latency_sec", "N/A")
        err_lines = "\n".join(f"- `{e}`" for e in errors) if errors else "_None_"
        status_md = f"**Latency:** {latency} s | **Errors ({len(errors)}):**\n{err_lines}"
        return report_md, fault_rows, source_rows, yolo_img, status_md
    except Exception as exc:
        return f"### Analysis Failed\n`{exc}`", [], [], None, f"**Latency:** N/A | **Errors (1):**\n- `{exc}`"
    finally:
        if tmpdir and tmpdir.exists():
            shutil.rmtree(tmpdir, ignore_errors=True)


def build_ui() -> gr.Blocks:
    """Build and return the Gradio Blocks interface."""
    with gr.Blocks(title="PCB-RAG Power Electronics Analyzer") as demo:
        gr.Markdown("# PCB-RAG: Power Electronics Design Analyzer\nUpload a KiCad schematic/PCB, board photo, or PDF schematic/datasheet.")
        with gr.Row():
            with gr.Column(scale=1):
                file_in = gr.File(
                    label="Design File (.kicad_sch, .kicad_pcb, .zip, PNG/JPG, PDF)",
                    file_types=[".kicad_sch", ".kicad_pcb", ".zip", ".png", ".jpg", ".jpeg", ".pdf"],
                    type="filepath",
                )
                prompt_in = gr.Textbox(label="Analysis Prompt", value="Analyze power rails, component ratings, and PCB design faults.", lines=3)
                rag_chk = gr.Checkbox(label="Use RAG (Chroma Datasheets)", value=config.USE_RAG)
                submit_btn = gr.Button("Analyze Design", variant="primary")
                status_out = gr.Markdown("**Latency:** — | **Errors:** —")
                yolo_out = gr.Image(label="YOLO-Annotated PCB (when available)", type="pil")
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("Report (Markdown)"):
                        report_out = gr.Markdown("Upload a file and click **Analyze Design**.")
                    with gr.Tab("Faults Table"):
                        faults_out = gr.Dataframe(headers=["Category", "Severity", "Issue", "Evidence", "Confidence", "Suggested Fix"], wrap=True)
                    with gr.Tab("Sources (Retrieved Passages)"):
                        sources_out = gr.Dataframe(headers=["Tag", "Source", "Score", "Text"], wrap=True)

        submit_btn.click(
            fn=run_analysis,
            inputs=[file_in, prompt_in, rag_chk],
            outputs=[report_out, faults_out, sources_out, yolo_out, status_out],
        )
    return demo


if __name__ == "__main__":
    build_ui().launch(share=True)
