"""Idempotent ingestion of corporate Markdown knowledge base into Qdrant.

Splits Markdown documents structurally by headers (H1/H2/H3) followed by
recursive character chunking, parses YAML frontmatter metadata into Qdrant
payloads, embeds locally on CPU via paraphrase-multilingual-MiniLM-L12-v2,
and builds keyword payload indexes for filtered semantic retrieval.
"""

from __future__ import annotations

import argparse
import hashlib
import time
import uuid
from pathlib import Path
from typing import Any

import yaml
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

from src.config.settings import get_settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"


def parse_markdown_with_frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    """Extract YAML frontmatter metadata and Markdown body from a document."""
    raw_text = path.read_text(encoding="utf-8")
    metadata: dict[str, Any] = {"source_file": path.name}
    body = raw_text

    if raw_text.startswith("---"):
        parts = raw_text.split("---", 2)
        if len(parts) == 3:
            parsed = yaml.safe_load(parts[1]) or {}
            if isinstance(parsed, dict):
                metadata.update(parsed)
            body = parts[2].strip()

    # Normalize comma-separated applies_to_complaint into a clean list[str]
    applies = metadata.get("applies_to_complaint", "")
    if isinstance(applies, str):
        metadata["applies_to_complaint"] = [
            item.strip() for item in applies.split(",") if item.strip()
        ]
    elif not isinstance(applies, list):
        metadata["applies_to_complaint"] = []

    if "updated_at" in metadata:
        metadata["updated_at"] = str(metadata["updated_at"])

    return metadata, body


def chunk_knowledge_base(
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[dict[str, Any]]:
    """Load and structurally chunk all Markdown files in knowledge_base/."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ],
        strip_headers=False,
    )
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    md_files = sorted(kb_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No Markdown files found in {kb_dir}")

    chunks: list[dict[str, Any]] = []
    for path in md_files:
        doc_meta, body = parse_markdown_with_frontmatter(path)
        header_docs = header_splitter.split_text(body)
        sub_docs = char_splitter.split_documents(header_docs)

        for idx, sub_doc in enumerate(sub_docs):
            section_parts = [
                sub_doc.metadata.get("h1"),
                sub_doc.metadata.get("h2"),
                sub_doc.metadata.get("h3"),
            ]
            section_label = " > ".join(p for p in section_parts if p) or doc_meta.get(
                "title", path.stem
            )
            doc_title = doc_meta.get("title", path.stem)
            doc_id = doc_meta.get("doc_id", path.stem)

            # Prefix context header so embeddings capture document title + section
            enriched_text = f"[{doc_id} | {doc_title} | {section_label}]\n{sub_doc.page_content.strip()}"
            stable_key = f"{path.name}::{idx}::{hashlib.md5(enriched_text.encode('utf-8')).hexdigest()[:12]}"
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, stable_key))

            payload = {
                **doc_meta,
                "chunk_index": idx,
                "section": section_label,
                "h1": sub_doc.metadata.get("h1", ""),
                "h2": sub_doc.metadata.get("h2", ""),
                "h3": sub_doc.metadata.get("h3", ""),
                "text": sub_doc.page_content.strip(),
                "enriched_text": enriched_text,
            }
            chunks.append({"id": point_id, "payload": payload, "text": enriched_text})

    return chunks


def ingest_knowledge_base(
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    recreate: bool = True,
) -> dict[str, Any]:
    """Chunk, embed locally on CPU, and upsert all knowledge base docs into Qdrant."""
    settings = get_settings()
    t0 = time.perf_counter()

    chunks = chunk_knowledge_base(kb_dir=kb_dir)
    doc_files = sorted({c["payload"]["source_file"] for c in chunks})
    print(f"[RAG] Prepared {len(chunks)} chunks from {len(doc_files)} Markdown documents.")

    print(f"[RAG] Loading embedding model on CPU: {settings.nlp_embedding_model}")
    embedder = SentenceTransformer(settings.nlp_embedding_model, device="cpu")
    vectors = embedder.encode(
        [c["text"] for c in chunks],
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vector_dim = int(vectors.shape[1])

    print(
        f"[RAG] Connecting to Qdrant ({settings.qdrant_url}) -> "
        f"collection '{settings.qdrant_collection}' (dim={vector_dim})..."
    )
    client = QdrantClient(
        url=settings.qdrant_url,
        timeout=15,
        check_compatibility=False,
    )

    if recreate and client.collection_exists(settings.qdrant_collection):
        client.delete_collection(settings.qdrant_collection)

    if not client.collection_exists(settings.qdrant_collection):
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
        )

    for field in ("doc_id", "doc_type", "department", "applies_to_complaint", "source_file"):
        client.create_payload_index(
            collection_name=settings.qdrant_collection,
            field_name=field,
            field_schema=PayloadSchemaType.KEYWORD,
        )

    points = [
        PointStruct(
            id=chunk["id"],
            vector=vec.tolist(),
            payload=chunk["payload"],
        )
        for chunk, vec in zip(chunks, vectors, strict=True)
    ]
    client.upsert(collection_name=settings.qdrant_collection, points=points, wait=True)

    info = client.get_collection(settings.qdrant_collection)
    elapsed = time.perf_counter() - t0
    print("\n=== Qdrant Ingestion Summary ===")
    print(f"  Collection       : {settings.qdrant_collection}")
    print(f"  Documents        : {len(doc_files)}")
    print(f"  Indexed points   : {info.points_count}")
    print(f"  Vector dimension : {vector_dim}")
    print(f"  Elapsed time     : {elapsed:.2f}s")

    return {
        "collection": settings.qdrant_collection,
        "documents": len(doc_files),
        "points": int(info.points_count or 0),
        "vector_dim": vector_dim,
        "elapsed_seconds": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chunk, embed, and index corporate knowledge base documents into Qdrant."
    )
    parser.add_argument(
        "--no-recreate",
        action="store_true",
        help="Upsert into existing collection instead of recreating it cleanly.",
    )
    args = parser.parse_args()
    ingest_knowledge_base(recreate=not args.no_recreate)


if __name__ == "__main__":
    main()
