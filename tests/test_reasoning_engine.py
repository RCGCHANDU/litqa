"""
Tests for reasoning_engine module.

Tests prompt construction and citation formatting without requiring
an actual LLM model file. LLM calls are mocked.
"""

from unittest.mock import patch, MagicMock
from typing import Any

import pytest

from reasoning_engine import (
    ReasoningEngine,
    format_context,
    format_references,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
)


# ──────────── Sample Data ────────────────────────────────────────────

DUMMY_RESULTS: list[dict[str, Any]] = [
    {
        "paper_id": 1,
        "title": "Attention Is All You Need",
        "authors": "Vaswani et al.",
        "year": 2017,
        "venue": "NeurIPS",
        "chunk_text": "The Transformer relies on self-attention to draw global dependencies.",
        "score": 0.92,
    },
    {
        "paper_id": 2,
        "title": "BERT: Pre-training of Deep Bidirectional Transformers",
        "authors": "Devlin et al.",
        "year": 2019,
        "venue": "NAACL",
        "chunk_text": "BERT uses a masked language model objective for pre-training.",
        "score": 0.85,
    },
]


# ──────────── Tests — Formatting ─────────────────────────────────────


class TestFormatContext:
    def test_numbered_sources(self) -> None:
        ctx = format_context(DUMMY_RESULTS)
        assert "[1]" in ctx
        assert "[2]" in ctx

    def test_contains_titles(self) -> None:
        ctx = format_context(DUMMY_RESULTS)
        assert "Attention Is All You Need" in ctx
        assert "BERT" in ctx

    def test_contains_chunk_text(self) -> None:
        ctx = format_context(DUMMY_RESULTS)
        assert "self-attention" in ctx
        assert "masked language model" in ctx

    def test_empty_results(self) -> None:
        ctx = format_context([])
        assert ctx == ""


class TestFormatReferences:
    def test_reference_numbers(self) -> None:
        refs = format_references(DUMMY_RESULTS)
        assert "[1]" in refs
        assert "[2]" in refs

    def test_includes_year(self) -> None:
        refs = format_references(DUMMY_RESULTS)
        assert "2017" in refs
        assert "2019" in refs

    def test_includes_venue(self) -> None:
        refs = format_references(DUMMY_RESULTS)
        assert "NeurIPS" in refs

    def test_includes_relevance_score(self) -> None:
        refs = format_references(DUMMY_RESULTS)
        assert "0.9200" in refs


# ──────────── Tests — Prompt Building ────────────────────────────────


def _make_engine() -> ReasoningEngine:
    """Create a ReasoningEngine without loading a model."""
    engine = ReasoningEngine.__new__(ReasoningEngine)
    engine.model_path = "fake.gguf"
    engine.n_gpu_layers = 0
    engine.context_length = 4096
    engine._llm = None
    return engine


class TestBuildPrompt:
    engine: ReasoningEngine  # class-level type declaration for Pyre

    def setup_method(self) -> None:
        self.engine = _make_engine()

    def test_system_prompt_content(self) -> None:
        sys_p, _ = self.engine.build_prompt("test?", DUMMY_RESULTS)
        assert "citation" in sys_p.lower() or "cite" in sys_p.lower()
        assert "[1]" in sys_p or "inline" in sys_p.lower()

    def test_user_prompt_contains_question(self) -> None:
        _, usr_p = self.engine.build_prompt("What is self-attention?", DUMMY_RESULTS)
        assert "What is self-attention?" in usr_p

    def test_user_prompt_contains_sources(self) -> None:
        _, usr_p = self.engine.build_prompt("test?", DUMMY_RESULTS)
        assert "[1]" in usr_p
        assert "Transformer" in usr_p


# ──────────── Tests — Answer Generation (mocked LLM) ─────────────────


class TestAnswer:
    engine: ReasoningEngine  # class-level type declaration for Pyre

    def setup_method(self) -> None:
        self.engine = _make_engine()

    def test_empty_results_message(self) -> None:
        answer = self.engine.answer("test?", [])
        assert "no relevant" in answer.lower()

    @patch("reasoning_engine.ReasoningEngine._get_llm")
    def test_answer_with_mock_llm(self, mock_get_llm: MagicMock) -> None:
        mock_llm = MagicMock()
        mock_llm.create_chat_completion.return_value = {
            "choices": [
                {
                    "message": {
                        "content": (
                            "Self-attention allows the model to weigh different "
                            "positions in the input [1]. BERT extends this with "
                            "bidirectional pre-training [2].\n\n"
                            "References:\n"
                            "[1] Vaswani et al., 2017\n"
                            "[2] Devlin et al., 2019"
                        )
                    }
                }
            ]
        }
        mock_get_llm.return_value = mock_llm

        answer = self.engine.answer("What is self-attention?", DUMMY_RESULTS)
        assert "[1]" in answer
        assert "[2]" in answer
        assert "self-attention" in answer.lower()

    @patch("reasoning_engine.ReasoningEngine._get_llm")
    def test_references_appended_when_missing(self, mock_get_llm: MagicMock) -> None:
        """If the LLM doesn't include a References section, one is appended."""
        mock_llm = MagicMock()
        mock_llm.create_chat_completion.return_value = {
            "choices": [
                {"message": {"content": "Answer without refs [1]."}}
            ]
        }
        mock_get_llm.return_value = mock_llm

        answer = self.engine.answer("test?", DUMMY_RESULTS)
        assert "references" in answer.lower()
        assert "Attention Is All You Need" in answer
