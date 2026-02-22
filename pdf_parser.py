"""
Module 1 — PDF Parser
=====================
Extracts raw text, metadata, and structured sections from text-based PDFs.

Dependencies:
    pip install PyMuPDF

Usage:
    from pdf_parser import parse_pdf
    result = parse_pdf("papers/attention.pdf")
    print(result["metadata"]["title"])
    print(result["sections"].keys())
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF


# ────────────────────────── Text Extraction ──────────────────────────


def extract_text(pdf_path: str | Path) -> str:
    """
    Extract the full plain-text content of a PDF.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A single string with the concatenated text of every page.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(str(pdf_path))
    pages: list[str] = []
    for page in doc:
        pages.append(page.get_text("text"))
    doc.close()
    return "\n".join(pages)


# ────────────────────────── Metadata Extraction ──────────────────────


def extract_metadata(pdf_path: str | Path) -> dict[str, Any]:
    """
    Extract paper metadata from the PDF's built-in metadata and
    first-page heuristics.

    Returns:
        dict with keys: title, authors, year, venue, num_pages.

    Heuristic rules:
      - *title*: PDF metadata → first non-empty line of page 1.
      - *authors*: PDF metadata → second non-empty line of page 1.
      - *year*: first 4-digit year found in metadata or first page.
      - *venue*: PDF metadata "subject" field (often empty).
    """
    pdf_path = Path(pdf_path)
    doc = fitz.open(str(pdf_path))
    meta = doc.metadata or {}
    first_page_text = doc[0].get_text("text") if len(doc) > 0 else ""
    num_pages = len(doc)
    doc.close()

    # --- title ---
    title = (meta.get("title") or "").strip()
    if not title:
        lines = [ln.strip() for ln in first_page_text.split("\n") if ln.strip()]
        title = lines[0] if lines else "Unknown"

    # --- authors ---
    authors = (meta.get("author") or "").strip()
    if not authors:
        lines = [ln.strip() for ln in first_page_text.split("\n") if ln.strip()]
        authors = lines[1] if len(lines) > 1 else "Unknown"

    # --- year ---
    year_str = (meta.get("creationDate") or "") + " " + first_page_text[:500]
    year_match = re.search(r"(19|20)\d{2}", year_str)
    year = int(year_match.group()) if year_match else None

    # --- venue ---
    venue = (meta.get("subject") or "").strip() or None

    return {
        "title": title,
        "authors": authors,
        "year": year,
        "venue": venue,
        "num_pages": num_pages,
    }


# ────────────────────────── Section Splitting ────────────────────────

# Common section headings in CS papers (case-insensitive).
_SECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("abstract",     re.compile(r"^\s*abstract\s*$", re.IGNORECASE | re.MULTILINE)),
    ("introduction", re.compile(r"^\s*\d*\.?\s*introduction\s*$", re.IGNORECASE | re.MULTILINE)),
    ("related_work", re.compile(r"^\s*\d*\.?\s*related\s+work\s*$", re.IGNORECASE | re.MULTILINE)),
    ("methods",      re.compile(r"^\s*\d*\.?\s*(method(s|ology)?|approach|model|framework)\s*$",
                                re.IGNORECASE | re.MULTILINE)),
    ("experiments",  re.compile(r"^\s*\d*\.?\s*(experiments?|experimental\s+setup)\s*$",
                                re.IGNORECASE | re.MULTILINE)),
    ("results",      re.compile(r"^\s*\d*\.?\s*(results?|evaluation)\s*$",
                                re.IGNORECASE | re.MULTILINE)),
    ("discussion",   re.compile(r"^\s*\d*\.?\s*discussion\s*$", re.IGNORECASE | re.MULTILINE)),
    ("conclusion",   re.compile(r"^\s*\d*\.?\s*(conclusion(s)?|summary)\s*$",
                                re.IGNORECASE | re.MULTILINE)),
    ("references",   re.compile(r"^\s*\d*\.?\s*references\s*$", re.IGNORECASE | re.MULTILINE)),
]


def extract_sections(text: str) -> dict[str, str]:
    """
    Split full paper text into named sections using heading-regex matching.

    Args:
        text: The full plain-text of the paper.

    Returns:
        dict mapping section name → section body text.
        Includes a special key ``"full_text"`` with the entire text.
        Sections not found are omitted.
    """
    # Find (position, section_name) for every matched heading.
    hits: list[tuple[int, str]] = []
    for name, pattern in _SECTION_PATTERNS:
        m = pattern.search(text)
        if m:
            hits.append((m.end(), name))

    # Sort by position in the text.
    hits.sort(key=lambda x: x[0])

    sections: dict[str, str] = {"full_text": text}
    for idx, (start, name) in enumerate(hits):
        end = hits[idx + 1][0] if idx + 1 < len(hits) else len(text)
        body = text[start:end].strip()
        # Remove the next section's heading from the tail (if present).
        if idx + 1 < len(hits):
            next_name = hits[idx + 1][1]
            for _, pat in _SECTION_PATTERNS:
                m = pat.search(body)
                if m and m.start() > len(body) // 2:
                    body = body[: m.start()].strip()
                    break
        sections[name] = body

    return sections


# ────────────────────────── Convenience Wrapper ──────────────────────


def parse_pdf(pdf_path: str | Path) -> dict[str, Any]:
    """
    One-call entry point: extracts text, metadata, and sections.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        dict with keys: ``metadata``, ``sections``, ``raw_text``.
    """
    text = extract_text(pdf_path)
    metadata = extract_metadata(pdf_path)
    sections = extract_sections(text)
    return {
        "metadata": metadata,
        "sections": sections,
        "raw_text": text,
    }


# ────────────────────────── Example Usage ────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pdf_parser.py <path_to_pdf>")
        sys.exit(1)

    result = parse_pdf(sys.argv[1])
    meta = result["metadata"]
    print(f"Title   : {meta['title']}")
    print(f"Authors : {meta['authors']}")
    print(f"Year    : {meta['year']}")
    print(f"Venue   : {meta['venue']}")
    print(f"Pages   : {meta['num_pages']}")
    print(f"\nSections found: {[k for k in result['sections'] if k != 'full_text']}")
    for name, body in result["sections"].items():
        if name != "full_text":
            print(f"\n--- {name} (first 200 chars) ---")
            print(body[:200])
