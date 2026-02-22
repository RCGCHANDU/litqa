"""
Tests for knowledge_base module.

Uses an in-memory SQLite database and mocked embeddings to test
CRUD operations and semantic search without requiring a GPU or
sentence-transformers model download.
"""

from unittest.mock import patch, MagicMock

import numpy as np
import pytest

import knowledge_base as kb_mod
from knowledge_base import KnowledgeBase, chunk_text


# ──────────── Mock Embedding Helper ──────────────────────────────────

EMBED_DIM = 384  # matches config.EMBEDDING_DIMENSION


def _mock_generate_embeddings(texts):
    """Deterministic mock: hash each text to produce a fixed vector."""
    vecs = []
    for t in texts:
        rng = np.random.RandomState(hash(t) % 2**31)
        vec = rng.randn(EMBED_DIM).astype(np.float32)
        vec /= np.linalg.norm(vec)  # unit vector
        vecs.append(vec)
    return np.array(vecs)


# ──────────── Fixtures ───────────────────────────────────────────────


@pytest.fixture
def kb():
    """Create an in-memory KB with mocked embeddings."""
    with patch.object(kb_mod, "generate_embeddings", side_effect=_mock_generate_embeddings):
        database = KnowledgeBase(":memory:")
        yield database
    database.close()


@pytest.fixture
def populated_kb(kb):
    """KB pre-loaded with two papers."""
    with patch.object(kb_mod, "generate_embeddings", side_effect=_mock_generate_embeddings):
        kb.add_paper(
            metadata={"title": "Attention Is All You Need", "authors": "Vaswani et al.",
                       "year": 2017, "venue": "NeurIPS"},
            sections={"abstract": "We propose the Transformer ...",
                       "methods": "Multi-head attention is used."},
            claims=["Our model outperforms previous approaches."],
            datasets=["WMT"],
            raw_text="The Transformer uses self-attention for sequence modelling. "
                     "Multi-head attention enables the model to jointly attend to "
                     "information from different representation subspaces.",
        )
        kb.add_paper(
            metadata={"title": "BERT: Pre-training of Deep Bidirectional Transformers",
                       "authors": "Devlin et al.", "year": 2019, "venue": "NAACL"},
            sections={"abstract": "We introduce BERT, a bidirectional Transformer."},
            claims=["BERT achieves state-of-the-art on eleven NLP tasks."],
            datasets=["GLUE", "SQuAD"],
            raw_text="BERT uses a masked language model objective. "
                     "Fine-tuning BERT is straightforward for downstream tasks.",
        )
    return kb


# ──────────── Tests — Chunking ───────────────────────────────────────


class TestChunkText:
    def test_empty_text(self):
        assert chunk_text("") == []

    def test_short_text(self):
        chunks = chunk_text("hello world", chunk_size=10, overlap=0)
        assert len(chunks) == 1
        assert chunks[0] == "hello world"

    def test_overlap(self):
        text = " ".join(str(i) for i in range(20))
        chunks = chunk_text(text, chunk_size=10, overlap=3)
        assert len(chunks) >= 2
        # Check overlap: last 3 words of chunk 0 should start chunk 1
        words0 = chunks[0].split()
        words1 = chunks[1].split()
        assert words0[-3:] == words1[:3]


# ──────────── Tests — DB Operations ──────────────────────────────────


class TestKnowledgeBaseDB:
    def test_add_paper_returns_id(self, kb):
        with patch.object(kb_mod, "generate_embeddings", side_effect=_mock_generate_embeddings):
            pid = kb.add_paper(
                metadata={"title": "Test Paper"},
                sections={}, claims=[], datasets=[],
                raw_text="Some sample text for embedding.",
            )
        assert isinstance(pid, int)
        assert pid >= 1

    def test_list_papers(self, populated_kb):
        papers = populated_kb.list_papers()
        assert len(papers) == 2
        titles = [p["title"] for p in papers]
        assert "Attention Is All You Need" in titles

    def test_get_paper(self, populated_kb):
        paper = populated_kb.get_paper(1)
        assert paper is not None
        assert paper["title"] == "Attention Is All You Need"
        assert "claims" in paper
        assert "datasets" in paper
        assert "sections" in paper

    def test_get_nonexistent_paper(self, populated_kb):
        assert populated_kb.get_paper(999) is None


# ──────────── Tests — Semantic Search ────────────────────────────────


class TestSearch:
    def test_returns_results(self, populated_kb):
        with patch.object(kb_mod, "generate_embeddings", side_effect=_mock_generate_embeddings):
            results = populated_kb.search("self-attention mechanism", top_k=3)
        assert len(results) > 0

    def test_result_structure(self, populated_kb):
        with patch.object(kb_mod, "generate_embeddings", side_effect=_mock_generate_embeddings):
            results = populated_kb.search("transformer", top_k=1)
        r = results[0]
        assert "paper_id" in r
        assert "title" in r
        assert "chunk_text" in r
        assert "score" in r

    def test_top_k_respected(self, populated_kb):
        with patch.object(kb_mod, "generate_embeddings", side_effect=_mock_generate_embeddings):
            results = populated_kb.search("attention", top_k=1)
        assert len(results) <= 1

    def test_scores_are_sorted(self, populated_kb):
        with patch.object(kb_mod, "generate_embeddings", side_effect=_mock_generate_embeddings):
            results = populated_kb.search("neural network", top_k=5)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)
