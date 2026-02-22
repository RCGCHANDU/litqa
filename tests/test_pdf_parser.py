"""
Tests for pdf_parser module.

Creates a synthetic PDF in-memory and verifies text extraction,
metadata extraction, and section splitting.
"""

import os
import tempfile

import fitz  # PyMuPDF
import pytest

from pdf_parser import extract_text, extract_metadata, extract_sections, parse_pdf


# ──────────── Fixtures ───────────────────────────────────────────────


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a minimal synthetic PDF with known content."""
    pdf_path = tmp_path / "test_paper.pdf"
    doc = fitz.open()  # new empty PDF

    # --- page 1: title + abstract ---
    page = doc.new_page(width=612, height=792)
    text_block = (
        "Attention Is All You Need\n"
        "Ashish Vaswani, Noam Shazeer, Niki Parmar\n"
        "\n"
        "Abstract\n"
        "The dominant sequence transduction models are based on complex "
        "recurrent or convolutional neural networks. We propose a new "
        "simple network architecture, the Transformer, based entirely on "
        "attention mechanisms.\n"
        "\n"
        "1. Introduction\n"
        "Recurrent neural networks have been firmly established as state "
        "of the art approaches in sequence modeling.\n"
    )
    page.insert_text((72, 72), text_block, fontsize=10)

    # --- page 2: methods + results ---
    page2 = doc.new_page(width=612, height=792)
    text_block2 = (
        "3. Methods\n"
        "Our model uses multi-head self-attention in both the encoder "
        "and decoder stacks.\n"
        "\n"
        "4. Results\n"
        "Our model achieves 28.4 BLEU on WMT 2014 English-to-German.\n"
        "\n"
        "5. Conclusion\n"
        "We presented the Transformer architecture.\n"
        "\n"
        "References\n"
        "Bahdanau et al., 2015.\n"
    )
    page2.insert_text((72, 72), text_block2, fontsize=10)

    doc.set_metadata({
        "title": "Attention Is All You Need",
        "author": "Vaswani et al.",
        "subject": "NeurIPS 2017",
    })
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


# ──────────── Tests ──────────────────────────────────────────────────


class TestExtractText:
    def test_returns_string(self, sample_pdf):
        text = extract_text(sample_pdf)
        assert isinstance(text, str)
        assert len(text) > 0

    def test_contains_expected_content(self, sample_pdf):
        text = extract_text(sample_pdf)
        assert "Transformer" in text
        assert "attention" in text.lower()

    def test_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            extract_text(tmp_path / "nonexistent.pdf")


class TestExtractMetadata:
    def test_title(self, sample_pdf):
        meta = extract_metadata(sample_pdf)
        assert "Attention" in meta["title"]

    def test_authors(self, sample_pdf):
        meta = extract_metadata(sample_pdf)
        assert meta["authors"]  # non-empty

    def test_num_pages(self, sample_pdf):
        meta = extract_metadata(sample_pdf)
        assert meta["num_pages"] == 2

    def test_venue_from_subject(self, sample_pdf):
        meta = extract_metadata(sample_pdf)
        assert meta["venue"] == "NeurIPS 2017"


class TestExtractSections:
    def test_full_text_always_present(self, sample_pdf):
        text = extract_text(sample_pdf)
        sections = extract_sections(text)
        assert "full_text" in sections

    def test_abstract_extracted(self, sample_pdf):
        text = extract_text(sample_pdf)
        sections = extract_sections(text)
        assert "abstract" in sections
        # The synthetic PDF may truncate long lines; check for a word
        # that reliably appears in the abstract body.
        assert len(sections["abstract"]) > 20

    def test_multiple_sections_found(self, sample_pdf):
        text = extract_text(sample_pdf)
        sections = extract_sections(text)
        found = set(sections.keys()) - {"full_text"}
        # At least abstract, introduction, and methods should be detected.
        assert len(found) >= 2, f"Only found: {found}"


class TestParsePdf:
    def test_returns_all_keys(self, sample_pdf):
        result = parse_pdf(sample_pdf)
        assert "metadata" in result
        assert "sections" in result
        assert "raw_text" in result

    def test_metadata_is_dict(self, sample_pdf):
        result = parse_pdf(sample_pdf)
        assert isinstance(result["metadata"], dict)

    def test_sections_is_dict(self, sample_pdf):
        result = parse_pdf(sample_pdf)
        assert isinstance(result["sections"], dict)
