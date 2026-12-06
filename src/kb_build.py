"""Build and query a persistent ChromaDB knowledge base from datasheets & PDFs."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer

from config import CHUNK_SIZE, EMBEDDING_MODEL, OVERLAP, TOP_K, settings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def get_embedder(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the sentence-transformers embedding model."""
    return SentenceTransformer(model_name)


def get_chroma_collection(
    chroma_dir: Path | None = None,
    collection_name: str | None = None,
) -> chromadb.Collection:
    """Open or create the persistent ChromaDB cosine-similarity collection."""
    target_dir = chroma_dir or settings.chroma_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(target_dir))
    return client.get_or_create_collection(
        name=collection_name or settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[str]:
    """Split text into overlapping character chunks with clean boundary breaks."""
    cleaned = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n")).strip()
    if not cleaned:
        return []

    safe_size = max(100, chunk_size)
    safe_overlap = max(0, min(overlap, safe_size - 20))
    chunks: list[str] = []
    start = 0

    while start < len(cleaned):
        end = min(start + safe_size, len(cleaned))
        if end < len(cleaned):
            floor = start + int(safe_size * 0.65)
            window = cleaned[floor:end]
            split_pos = max(window.rfind("\n"), window.rfind(" "))
            if split_pos > 0:
                end = floor + split_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - safe_overlap)

    return chunks


def extract_document_pages(file_path: Path) -> list[tuple[int, str]]:
    """Extract (page_number, text) pairs from a PDF, TXT, or MD file."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        pages: list[tuple[int, str]] = []
        with fitz.open(file_path) as doc:
            for idx, page in enumerate(doc, start=1):
                txt = page.get_text("text").strip()
                if txt:
                    pages.append((idx, txt))
        return pages
    if suffix in {".txt", ".md"}:
        txt = file_path.read_text(encoding="utf-8", errors="replace").strip()
        return [(1, txt)] if txt else []
    raise ValueError(f"Unsupported KB file type: {file_path.suffix}")


def build_knowledge_base(
    kb_dir: Path | None = None,
    chroma_dir: Path | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Ingest PDF/TXT/MD documents into ChromaDB with BGE embeddings."""
    source_dir = kb_dir or settings.kb_dir
    source_dir.mkdir(parents=True, exist_ok=True)
    target_chroma = chroma_dir or settings.chroma_dir

    if reset:
        client = chromadb.PersistentClient(path=str(target_chroma))
        try:
            client.delete_collection(settings.chroma_collection)
        except Exception:
            pass

    collection = get_chroma_collection(target_chroma)
    files = sorted(
        p for p in source_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"}
    )

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict[str, Any]] = []
    warnings: list[str] = []
    files_indexed = 0

    for file_path in files:
        try:
            pages = extract_document_pages(file_path)
            if not pages:
                warnings.append(f"No extractable text (possibly scanned PDF): {file_path.name}")
                continue
            files_indexed += 1
            for page_num, page_text in pages:
                for c_idx, chunk in enumerate(chunk_text(page_text)):
                    ids.append(f"{file_path.name}::p{page_num}::c{c_idx}")
                    docs.append(chunk)
                    metas.append({"source": file_path.name, "page": page_num, "chunk_idx": c_idx})
        except Exception as exc:
            warnings.append(f"Skipped {file_path.name}: {exc}")

    if docs:
        embedder = get_embedder()
        vectors = embedder.encode(docs, normalize_embeddings=True, show_progress_bar=False).tolist()
        batch_size = 128
        for i in range(0, len(docs), batch_size):
            collection.upsert(
                ids=ids[i : i + batch_size],
                documents=docs[i : i + batch_size],
                metadatas=metas[i : i + batch_size],
                embeddings=vectors[i : i + batch_size],
            )

    return {
        "files_indexed": files_indexed,
        "chunks_added": len(docs),
        "total_chunks": collection.count(),
        "warnings": warnings,
    }


def query_knowledge_base(
    queries: list[str],
    top_k: int = TOP_K,
    chroma_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve, merge, deduplicate, and tag [S1]..[Sn] passages from ChromaDB."""
    clean_queries = [q.strip() for q in queries if q and q.strip()]
    if not clean_queries or top_k <= 0:
        return []

    collection = get_chroma_collection(chroma_dir)
    total = collection.count()
    if total == 0:
        return []

    embedder = get_embedder()
    prefixed = [f"{BGE_QUERY_PREFIX}{q}" for q in clean_queries]
    q_vecs = embedder.encode(prefixed, normalize_embeddings=True, show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings=q_vecs,
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    best_by_id: dict[str, dict[str, Any]] = {}
    for q_idx, q_text in enumerate(clean_queries):
        q_ids = (results.get("ids") or [[]])[q_idx]
        q_docs = (results.get("documents") or [[]])[q_idx]
        q_metas = (results.get("metadatas") or [[]])[q_idx]
        q_dists = (results.get("distances") or [[]])[q_idx]

        for cid, doc, meta, dist in zip(q_ids, q_docs, q_metas, q_dists):
            score = round(1.0 - float(dist), 4)
            prev = best_by_id.get(cid)
            if prev is None or score > prev["score"]:
                best_by_id[cid] = {
                    "chunk_id": cid,
                    "source": (meta or {}).get("source", "unknown"),
                    "page": (meta or {}).get("page", 1),
                    "score": score,
                    "matched_query": q_text,
                    "text": doc,
                }

    ranked = sorted(best_by_id.values(), key=lambda x: x["score"], reverse=True)[:top_k]
    for idx, item in enumerate(ranked, start=1):
        item["tag"] = f"S{idx}"
    return ranked
