"""Central configuration for PCB-RAG loaded from environment variables and Colab Secrets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _env_bool(name: str, default: bool) -> bool:
    """Parse a boolean environment variable safely."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def get_google_api_key() -> str:
    """Return GOOGLE_API_KEY from environment or Colab Secrets without hardcoding."""
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        try:
            from google.colab import userdata  # type: ignore

            key = (userdata.get("GOOGLE_API_KEY") or "").strip()
        except Exception:
            key = ""
    if not key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to env vars or Colab Secrets."
        )
    return key


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the PCB-RAG pipeline."""

    # Paths (Colab-friendly defaults; override via PCB_RAG_BASE_DIR)
    base_dir: Path = Path(os.getenv("PCB_RAG_BASE_DIR", "/content/drive/MyDrive/PCB-RAG"))
    kb_dir: Path = Path(os.getenv("PCB_RAG_KB_DIR", "/content/drive/MyDrive/PCB-RAG/kb"))
    chroma_dir: Path = Path(os.getenv("PCB_RAG_CHROMA_DIR", "/content/drive/MyDrive/PCB-RAG/chroma_db"))
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "pcb_datasheets")
    yolo_weights: Path = Path(os.getenv("YOLO_WEIGHTS_PATH", "/content/drive/MyDrive/PCB-RAG/runs/components-3/weights/best.pt"))
    # Models
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    # RAG parameters
    use_rag: bool = _env_bool("USE_RAG", True)
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    overlap: int = int(os.getenv("OVERLAP", "150"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    max_verifier_loops: int = int(os.getenv("MAX_VERIFIER_LOOPS", "2"))

    # Retry & safety limits
    max_retries: int = int(os.getenv("MAX_RETRIES", "4"))
    base_backoff_sec: float = float(os.getenv("BASE_BACKOFF_SEC", "2.0"))
    max_image_px: int = int(os.getenv("MAX_IMAGE_PX", "2000"))

    def ensure_dirs(self) -> None:
        """Create required working directories if they do not exist."""
        for folder in (self.base_dir, self.kb_dir, self.chroma_dir, self.yolo_weights.parent):
            folder.mkdir(parents=True, exist_ok=True)


# Module-level constants for direct import across M2-M8
settings = Settings()
USE_RAG: bool = settings.use_rag
CHUNK_SIZE: int = settings.chunk_size
OVERLAP: int = settings.overlap
TOP_K: int = settings.top_k
GEMINI_MODEL: str = settings.gemini_model
EMBEDDING_MODEL: str = settings.embedding_model
