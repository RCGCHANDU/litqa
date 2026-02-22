"""
Tests for info_extractor module.

Uses known text snippets and verifies that claims and datasets are
correctly identified by the heuristic extractors.
"""

import pytest

from info_extractor import extract_claims, extract_datasets, extract_all


# ──────────── Sample Texts ───────────────────────────────────────────

SAMPLE_TEXT = (
    "We show that self-attention outperforms recurrent architectures on "
    "long-range dependency tasks. Our method achieves a 2.5% improvement "
    "in BLEU score over previous state-of-the-art systems. "
    "The model was trained on WMT 2014 English-German data and evaluated "
    "on GLUE and SQuAD benchmarks. Results indicate significantly better "
    "generalisation compared to LSTMs. "
    "We propose the Transformer architecture as a replacement for "
    "recurrence in sequence-to-sequence models."
)

NO_CLAIMS_TEXT = (
    "This section describes the dataset preprocessing pipeline. "
    "Tokenization was performed using byte-pair encoding with a "
    "vocabulary size of 32,000 tokens."
)


# ──────────── Tests — Claims ─────────────────────────────────────────


class TestExtractClaims:
    def test_detects_we_show(self):
        claims = extract_claims(SAMPLE_TEXT)
        assert any("we show" in c.lower() for c in claims)

    def test_detects_outperforms(self):
        claims = extract_claims(SAMPLE_TEXT)
        assert any("outperforms" in c.lower() for c in claims)

    def test_detects_state_of_the_art(self):
        claims = extract_claims(SAMPLE_TEXT)
        assert any("state-of-the-art" in c.lower() or "state of the art" in c.lower()
                    for c in claims)

    def test_detects_improvement(self):
        claims = extract_claims(SAMPLE_TEXT)
        assert any("improvement" in c.lower() for c in claims)

    def test_detects_we_propose(self):
        claims = extract_claims(SAMPLE_TEXT)
        assert any("we propose" in c.lower() for c in claims)

    def test_no_claims_in_neutral_text(self):
        claims = extract_claims(NO_CLAIMS_TEXT)
        assert len(claims) == 0

    def test_returns_list(self):
        claims = extract_claims(SAMPLE_TEXT)
        assert isinstance(claims, list)
        assert all(isinstance(c, str) for c in claims)

    def test_deduplication(self):
        duplicate_text = SAMPLE_TEXT + " " + SAMPLE_TEXT
        claims = extract_claims(duplicate_text)
        lowered = [c.lower() for c in claims]
        assert len(lowered) == len(set(lowered))


# ──────────── Tests — Datasets ───────────────────────────────────────


class TestExtractDatasets:
    def test_detects_known_datasets(self):
        datasets = extract_datasets(SAMPLE_TEXT)
        names_lower = [d.lower() for d in datasets]
        assert "glue" in names_lower
        assert "squad" in names_lower

    def test_detects_contextual_dataset(self):
        text = "Our model was fine-tuned on CommonsenseQA dataset."
        datasets = extract_datasets(text)
        assert len(datasets) >= 1

    def test_returns_list_of_strings(self):
        datasets = extract_datasets(SAMPLE_TEXT)
        assert isinstance(datasets, list)
        assert all(isinstance(d, str) for d in datasets)

    def test_empty_text(self):
        datasets = extract_datasets("")
        assert datasets == []


# ──────────── Tests — Combined ───────────────────────────────────────


class TestExtractAll:
    def test_returns_dict_with_both_keys(self):
        result = extract_all(SAMPLE_TEXT)
        assert "claims" in result
        assert "datasets" in result

    def test_claims_non_empty(self):
        result = extract_all(SAMPLE_TEXT)
        assert len(result["claims"]) > 0

    def test_datasets_non_empty(self):
        result = extract_all(SAMPLE_TEXT)
        assert len(result["datasets"]) > 0
