"""
Module 3 — Knowledge Base
==========================
SQLite-backed knowledge base with sentence-transformer embeddings for
semantic search over ingested research papers.

Dependencies:
    pip install sentence-transformers numpy

Usage:
    from knowledge_base import KnowledgeBase
    kb = KnowledgeBase()
    kb.add_paper(metadata, sections, claims, datasets, raw_text)
    results = kb.search("attention mechanism", top_k=5)
"""

from __future__ import annotations

import io
import json
import sqlite3
import textwrap
from pathlib import Path
from typing import Any, Optional

import numpy as np

import config


# ──────────────────────── Embedding Helpers ───────────────────────────

# Lazy-loaded model singleton so import is fast.
_model = None


def _get_model():
    """Load the sentence-transformer model on first use."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    return _model


def generate_embeddings(texts: list[str]) -> np.ndarray:
    """
    Encode a list of text strings into dense vectors.

    Args:
        texts: List of text chunks.

    Returns:
        np.ndarray of shape (len(texts), EMBEDDING_DIMENSION).
    """
    model = _get_model()
    embeddings = model.encode(texts, show_progress_bar=False,
                              convert_to_numpy=True)
    return embeddings.astype(np.float32)


def _serialize_embedding(vec: np.ndarray) -> bytes:
    """Serialize a 1-D numpy array to bytes for SQLite BLOB storage."""
    buf = io.BytesIO()
    np.save(buf, vec)
    return buf.getvalue()


def _deserialize_embedding(blob: bytes) -> np.ndarray:
    """Deserialize bytes back to a 1-D numpy array."""
    buf = io.BytesIO(blob)
    return np.load(buf)


# ──────────────────────── Text Chunking ──────────────────────────────


def chunk_text(text: str,
               chunk_size: int = config.CHUNK_SIZE,
               overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping word-level chunks.

    Args:
        text:       Input text.
        chunk_size: Maximum number of words per chunk.
        overlap:    Words of overlap between consecutive chunks.

    Returns:
        list of text chunks.
    """
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    step = max(chunk_size - overlap, 1)  # guard against overlap >= chunk_size
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words: list[str] = list(words[start:end])  # type: ignore[arg-type]
        chunks.append(" ".join(chunk_words))
        start += step
    return chunks


# ──────────────────────── KnowledgeBase Class ────────────────────────


SCHEMA_VERSION = 2  # bump when schema changes


class KnowledgeBase:
    """
    SQLite-backed knowledge base with vector embeddings.

    Tables:
        schema_meta – key-value metadata (schema_version, …)
        papers      – paper metadata (title, authors, venue, year, filepath)
        sections    – named sections (abstract, methods, …)
        claims      – extracted claim sentences
        datasets    – datasets mentioned in the paper
        embeddings  – text chunks + serialized embedding vectors
    """

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = str(db_path or config.DB_PATH)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    # ── Schema ──────────────────────────────────────────────────

    def _get_schema_version(self) -> int:
        """Return the current schema version, or 0 if unversioned."""
        cur = self.conn.cursor()
        try:
            cur.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'")
            row = cur.fetchone()
            return int(row["value"]) if row else 0
        except sqlite3.OperationalError:
            return 0

    def _set_schema_version(self, version: int) -> None:
        cur = self.conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
            (str(version),),
        )

    def _backup_db(self) -> None:
        """Create a backup of the DB file before migration (skip for :memory:)."""
        import shutil
        if self.db_path == ":memory:":
            return
        backup = self.db_path + ".backup"
        if not Path(backup).exists():
            shutil.copy2(self.db_path, backup)

    def _init_db(self) -> None:
        """Create tables if needed and run schema migrations."""
        cur = self.conn.cursor()

        # --- Core tables (idempotent) ---
        cur.executescript(textwrap.dedent("""\
            CREATE TABLE IF NOT EXISTS schema_meta (
                key   TEXT PRIMARY KEY,
                value TEXT
            );

            CREATE TABLE IF NOT EXISTS papers (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                title     TEXT NOT NULL,
                authors   TEXT,
                venue     TEXT,
                year      INTEGER,
                filepath  TEXT,
                added_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS sections (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id  INTEGER NOT NULL REFERENCES papers(id),
                name      TEXT NOT NULL,
                content   TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS claims (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id  INTEGER NOT NULL REFERENCES papers(id),
                text      TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS datasets (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id  INTEGER NOT NULL REFERENCES papers(id),
                name      TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS embeddings (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id   INTEGER NOT NULL REFERENCES papers(id),
                chunk_text TEXT NOT NULL,
                embedding  BLOB NOT NULL
            );
        """))

        # --- Migrations ---
        current = self._get_schema_version()

        if current < SCHEMA_VERSION:
            if current > 0:
                self._backup_db()
            # Migration v0/v1 → v2: schema_meta table already created above.
            # Future migrations go here as elif blocks.
            self._set_schema_version(SCHEMA_VERSION)

        self.conn.commit()

    # ── CRUD ────────────────────────────────────────────────────

    def add_paper(
        self,
        metadata: dict[str, Any],
        sections: dict[str, str],
        claims: list[str],
        datasets: list[str],
        raw_text: str,
        pdf_path: str | None = None,
    ) -> int:
        """
        Ingest a fully-parsed paper into the knowledge base.

        Steps:
          1. Insert paper metadata.
          2. Insert sections.
          3. Insert claims and datasets.
          4. Chunk the raw text, generate embeddings, store them.

        Args:
            metadata:  dict with title, authors, venue, year.
            sections:  dict mapping section_name → text.
            claims:    list of claim sentences.
            datasets:  list of dataset names.
            raw_text:  full paper text (used for chunking/embedding).
            pdf_path:  original PDF path (stored for reference).

        Returns:
            The paper_id assigned by the database.
        """
        cur = self.conn.cursor()

        # 1. Paper metadata
        cur.execute(
            "INSERT INTO papers (title, authors, venue, year, filepath) VALUES (?, ?, ?, ?, ?)",
            (
                metadata.get("title", "Unknown"),
                metadata.get("authors", ""),
                metadata.get("venue"),
                metadata.get("year"),
                pdf_path,
            ),
        )
        paper_id: int = cur.lastrowid  # type: ignore[assignment]

        # 2. Sections
        for name, content in sections.items():
            if name == "full_text":
                continue
            cur.execute(
                "INSERT INTO sections (paper_id, name, content) VALUES (?, ?, ?)",
                (paper_id, name, content),
            )

        # 3. Claims
        for claim in claims:
            cur.execute(
                "INSERT INTO claims (paper_id, text) VALUES (?, ?)",
                (paper_id, claim),
            )

        # 4. Datasets
        for ds in datasets:
            cur.execute(
                "INSERT INTO datasets (paper_id, name) VALUES (?, ?)",
                (paper_id, ds),
            )

        # 5. Embeddings
        chunks = chunk_text(raw_text)
        if chunks:
            vectors = generate_embeddings(chunks)
            for chunk, vec in zip(chunks, vectors):
                cur.execute(
                    "INSERT INTO embeddings (paper_id, chunk_text, embedding) VALUES (?, ?, ?)",
                    (paper_id, chunk, _serialize_embedding(vec)),
                )

        self.conn.commit()
        return paper_id

    def list_papers(self) -> list[dict[str, Any]]:
        """Return a list of all papers in the KB (metadata only)."""
        cur = self.conn.cursor()
        cur.execute("SELECT id, title, authors, venue, year FROM papers ORDER BY id")
        return [dict(row) for row in cur.fetchall()]

    def get_paper(self, paper_id: int) -> Optional[dict[str, Any]]:
        """Fetch full details for a single paper."""
        cur = self.conn.cursor()
        cur.execute("SELECT * FROM papers WHERE id = ?", (paper_id,))
        row = cur.fetchone()
        if row is None:
            return None
        paper: dict[str, Any] = dict(row)

        cur.execute("SELECT name, content FROM sections WHERE paper_id = ?", (paper_id,))
        paper["sections"] = {r["name"]: r["content"] for r in cur.fetchall()}

        cur.execute("SELECT text FROM claims WHERE paper_id = ?", (paper_id,))
        paper["claims"] = [r["text"] for r in cur.fetchall()]

        cur.execute("SELECT name FROM datasets WHERE paper_id = ?", (paper_id,))
        paper["datasets"] = [r["name"] for r in cur.fetchall()]

        return paper

    # ── Semantic Search ─────────────────────────────────────────

    def search(self, query: str, top_k: int = config.DEFAULT_TOP_K) -> list[dict[str, Any]]:
        """
        Semantic search across all stored paper chunks.

        Args:
            query:  Natural-language query string.
            top_k:  Number of results to return.

        Returns:
            list of dicts, each with keys:
              paper_id, title, authors, year, chunk_text, score.
            Sorted by descending cosine similarity.
        """
        query_vec = generate_embeddings([query])[0]

        cur = self.conn.cursor()
        cur.execute("""\
            SELECT e.paper_id, e.chunk_text, e.embedding,
                   p.title, p.authors, p.year, p.venue
            FROM embeddings e
            JOIN papers p ON e.paper_id = p.id
        """)

        scored: list[tuple[float, dict[str, Any]]] = []
        for row in cur.fetchall():
            stored_vec = _deserialize_embedding(row["embedding"])
            # Cosine similarity
            sim = float(np.dot(query_vec, stored_vec) / (
                np.linalg.norm(query_vec) * np.linalg.norm(stored_vec) + 1e-9
            ))
            scored.append((sim, {
                "paper_id": row["paper_id"],
                "title": row["title"],
                "authors": row["authors"],
                "year": row["year"],
                "venue": row["venue"],
                "chunk_text": row["chunk_text"],
                "score": int(float(sim) * 10000) / 10000,
            }))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_results: list[tuple[float, dict[str, Any]]] = list(scored[:top_k])  # type: ignore[arg-type]
        return [item for _, item in top_results]

    # ── Cleanup ─────────────────────────────────────────────────

    def close(self) -> None:
        """Close the database connection."""
        self.conn.close()


# ────────────────────────── Example Usage ────────────────────────────

if __name__ == "__main__":
    kb = KnowledgeBase(":memory:")
    # Quick smoke test with dummy data
    pid = kb.add_paper(
        metadata={"title": "Attention Is All You Need", "authors": "Vaswani et al.",
                   "year": 2017, "venue": "NeurIPS"},
        sections={"abstract": "We propose the Transformer architecture..."},
        claims=["Our model outperforms previous approaches."],
        datasets=["WMT"],
        raw_text="The Transformer architecture uses self-attention for sequence modelling.",
    )
    results = kb.search("self-attention mechanism")
    print(f"Paper ID: {pid}")
    for r in results:
        print(f"  [{r['score']:.4f}] {r['title']} — {r['chunk_text'][:80]}")
    kb.close()
