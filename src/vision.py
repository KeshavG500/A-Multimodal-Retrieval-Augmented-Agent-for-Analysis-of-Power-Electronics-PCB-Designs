"""Multimodal Gemini vision, PyMuPDF PDF rendering, and optional YOLO detection."""

from __future__ import annotations

import io
import json
import os
import random
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import pymupdf
from google import genai
from google.genai import types
from PIL import Image

from config import GEMINI_MODEL, get_google_api_key, settings

try:
    from ultralytics import YOLO  # type: ignore
except ImportError:
    YOLO = None


@lru_cache(maxsize=1)
def _get_client() -> genai.Client:
    """Create and cache a google-genai client using env/Colab secret key."""
    return genai.Client(api_key=get_google_api_key())


def _resolve_model_name() -> str:
    """Resolve and sanitize GEMINI_MODEL from env or config.py."""
    raw = os.getenv("GEMINI_MODEL") or GEMINI_MODEL or "gemini-2.5-flash"
    cleaned = raw.strip().strip('"').strip("'")
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned or "gemini-2.5-flash"


def load_and_resize_image(path: str | Path, max_px: int = settings.max_image_px) -> Image.Image:
    """Load an image file as RGB and downscale its longest side to at most max_px."""
    img_path = Path(path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")
    with Image.open(img_path) as raw:
        img = raw.convert("RGB")
    img.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    return img


def render_pdf_pages(
    pdf_path: str | Path,
    max_pages: int = 3,
    dpi: int = 180,
) -> tuple[list[Image.Image], str]:
    """Render up to max_pages of a PDF to PIL images and extract embedded text."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    images: list[Image.Image] = []
    texts: list[str] = []
    with pymupdf.open(path) as doc:
        for idx, page in enumerate(doc):
            if idx >= max_pages:
                break
            pix = page.get_pixmap(dpi=dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            img.thumbnail((settings.max_image_px, settings.max_image_px), Image.Resampling.LANCZOS)
            images.append(img)
            page_txt = page.get_text("text").strip()
            if page_txt:
                texts.append(f"[Page {idx + 1}]\n{page_txt[:3000]}")
    return images, "\n\n".join(texts)


def call_gemini(
    prompt: str,
    images: list[Image.Image] | None = None,
    system_instruction: str | None = None,
    response_mime_type: str | None = None,
    response_schema: Any = None,
) -> str:
    """Call Gemini with optional images and exponential backoff on 429/503 errors."""
    client = _get_client()
    model_name = _resolve_model_name()
    contents: list[Any] = list(images or [])
    contents.append(prompt)

    cfg_args: dict[str, Any] = {}
    if system_instruction:
        cfg_args["system_instruction"] = system_instruction
    if response_mime_type:
        cfg_args["response_mime_type"] = response_mime_type
    if response_schema is not None:
        cfg_args["response_schema"] = response_schema
    config = types.GenerateContentConfig(**cfg_args) if cfg_args else None

    for attempt in range(1, settings.max_retries + 1):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            text = (resp.text or "").strip()
            if not text:
                raise RuntimeError("Gemini returned an empty response.")
            return text
        except Exception as exc:
            err = str(exc)
            if "unexpected model name format" in err or "NOT_FOUND" in err:
                available = [m.name for m in client.models.list()][:8]
                raise ValueError(
                    f"Invalid GEMINI_MODEL={model_name!r}. Set os.environ['GEMINI_MODEL'] to one of: {available}"
                ) from exc
            transient = any(k in err for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))
            if not transient or attempt == settings.max_retries:
                raise
            delay = settings.base_backoff_sec * (2 ** (attempt - 1)) + random.uniform(0.2, 1.0)
            time.sleep(min(45.0, delay))
    return ""


def detect_pcb_components_yolo(
    image: Image.Image,
    weights_path: Path | None = None,
    conf: float = 0.25,
) -> dict[str, Any]:
    """Run Ultralytics YOLO detection if weights exist; otherwise skip gracefully."""
    w_path = weights_path or settings.yolo_weights
    if YOLO is None:
        return {"status": "skipped", "detections": [], "reason": "ultralytics not installed."}
    if not w_path.exists():
        return {"status": "skipped", "detections": [], "reason": f"Weights missing: {w_path}"}
    try:
        model = YOLO(str(w_path))
        results = model.predict(source=image, conf=conf, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                detections.append({
                    "label": str(r.names.get(cls_id, cls_id)),
                    "confidence": round(float(box.conf[0]), 3),
                    "bbox_xyxy": [round(float(v), 1) for v in box.xyxy[0].tolist()],
                })
        return {"status": "ok", "detections": detections}
    except Exception as exc:
        return {"status": "error", "detections": [], "reason": str(exc)}


def _vision_inspect(images: list[Image.Image], context_text: str = "") -> dict[str, Any]:
    """Extract structured visual observations from PCB/schematic images via Gemini."""
    prompt = (
        "Inspect this power-electronics PCB or schematic image(s). Return compact JSON with keys: "
        '{"design_type": str, "components": [{"ref": str, "part_number": str, "package": str, "value": str}], '
        '"visible_markings": [str], "visual_anomalies": [str]}. '
        "Only report markings you can clearly read; use 'not determined' if illegible.\n"
        f"{context_text}"
    )
    raw = call_gemini(prompt, images=images, response_mime_type="application/json")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"design_type": "Power Electronics PCB", "components": [], "visible_markings": [], "visual_anomalies": [raw[:300]]}


def analyze_image(image_path: str | Path, user_prompt: str = "") -> dict[str, Any]:
    """Analyze a PNG/JPG PCB or schematic image using YOLO (optional) + Gemini vision."""
    img = load_and_resize_image(image_path)
    yolo_out = detect_pcb_components_yolo(img)
    context = f"User prompt: {user_prompt}\nYOLO detections: {json.dumps(yolo_out['detections'][:30])}"
    vision_obs = _vision_inspect([img], context_text=context)
    return {
        "images": [img],
        "yolo": yolo_out,
        "vision": vision_obs,
        "extracted_text": "",
        "summary_text": f"YOLO({yolo_out['status']}): {json.dumps(yolo_out['detections'][:20])}\nVision: {json.dumps(vision_obs)}",
    }


def analyze_pdf(pdf_path: str | Path, user_prompt: str = "") -> dict[str, Any]:
    """Analyze a schematic/datasheet PDF by rendering pages and extracting text."""
    images, pdf_text = render_pdf_pages(pdf_path)
    if not images:
        raise ValueError(f"No renderable pages in PDF: {pdf_path}")
    yolo_out = detect_pcb_components_yolo(images[0])
    context = f"User prompt: {user_prompt}\nPDF text excerpt:\n{pdf_text[:3000]}"
    vision_obs = _vision_inspect(images, context_text=context)
    return {
        "images": images,
        "yolo": yolo_out,
        "vision": vision_obs,
        "extracted_text": pdf_text,
        "summary_text": f"PDF pages={len(images)}\nVision: {json.dumps(vision_obs)}\nPDF Text:\n{pdf_text[:2500]}",
    }
