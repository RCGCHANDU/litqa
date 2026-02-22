"""
Module 2 — Information Extractor
=================================
Extracts semantic information (claims, datasets) from paper text using
lightweight heuristics and regex patterns.  No ML model required.

Dependencies:
    (none beyond stdlib)

Usage:
    from info_extractor import extract_all
    info = extract_all(paper_text)
    print(info["claims"])
    print(info["datasets"])
"""

from __future__ import annotations

import re


# ────────────────────────── Claim Extraction ─────────────────────────

# Signal phrases that often introduce a research claim.
_CLAIM_SIGNALS: list[re.Pattern] = [
    re.compile(r"\b(we (show|demonstrate|prove|find|observe|propose|introduce|present|report|achieve))\b",
               re.IGNORECASE),
    re.compile(r"\b(our (method|approach|model|framework|system|algorithm)\s+(achieves?|outperforms?|improves?|surpasses?))\b",
               re.IGNORECASE),
    re.compile(r"\b(results?\s+(show|indicate|suggest|demonstrate|confirm))\b",
               re.IGNORECASE),
    re.compile(r"\b(state[\-\s]of[\-\s]the[\-\s]art)\b", re.IGNORECASE),
    re.compile(r"\b(significantly\s+(better|worse|higher|lower|faster|improved))\b",
               re.IGNORECASE),
    re.compile(r"\b(outperforms?|surpasses?|exceeds?)\b", re.IGNORECASE),
    re.compile(r"\b(\d+(\.\d+)?%?\s+(improvement|gain|increase|reduction|decrease))\b",
               re.IGNORECASE),
]


def extract_claims(text: str) -> list[str]:
    """
    Extract sentences that are likely research claims.

    A sentence is considered a claim if it contains one or more *signal
    phrases* (e.g., "we show", "outperforms", "state-of-the-art").

    Args:
        text: Body text of the paper (or a section of it).

    Returns:
        De-duplicated list of claim sentences.
    """
    # Sentence split (simple: split on '. ' or '.\n')
    sentences = re.split(r"(?<=[.!?])\s+", text)
    claims: list[str] = []
    seen: set[str] = set()

    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) < 20 or len(sentence) > 600:
            continue  # skip very short (headings) or very long blobs
        for pattern in _CLAIM_SIGNALS:
            if pattern.search(sentence):
                normalised = sentence.lower()
                if normalised not in seen:
                    seen.add(normalised)
                    claims.append(sentence)
                break  # one match per sentence is enough

    return claims


# ────────────────────────── Dataset Extraction ───────────────────────

# Well-known CS benchmark datasets.
_KNOWN_DATASETS: list[str] = [
    "ImageNet", "CIFAR-10", "CIFAR-100", "MNIST", "Fashion-MNIST",
    "COCO", "MS COCO", "Pascal VOC", "SQuAD", "GLUE", "SuperGLUE",
    "WMT", "Penn Treebank", "WikiText", "WikiText-2", "WikiText-103",
    "SST-2", "MNLI", "QQP", "MRPC", "CoLA", "RTE", "WNLI",
    "AG News", "Yelp", "Amazon Reviews", "DBpedia",
    "KITTI", "Cityscapes", "ADE20K", "LFW",
    "LibriSpeech", "Common Crawl", "OpenWebText", "The Pile",
    "HumanEval", "MBPP", "GSM8K", "MATH", "BIG-bench",
    "MMLU", "TruthfulQA", "HellaSwag", "ARC", "WinoGrande",
]

# Pattern: "trained on <Name>", "evaluated on <Name>", "tested on <Name>"
_DATASET_CONTEXT_PATTERN = re.compile(
    r"\b(?:trained|evaluated|tested|fine-?tuned|benchmarked)\s+on\s+(?:the\s+)?([A-Z][\w\-\.]+(?:\s+[\w\-\.]+){0,3})",
    re.IGNORECASE,
)


def extract_datasets(text: str) -> list[str]:
    """
    Extract dataset names mentioned in the paper text.

    Strategy:
      1. Match against a list of well-known dataset names.
      2. Use contextual regex ("trained on X", "evaluated on X").

    Args:
        text: Body text of the paper.

    Returns:
        De-duplicated list of dataset names (original casing from first
        occurrence).
    """
    found: dict[str, str] = {}  # lowercase → original casing

    # 1. Known-dataset lookup
    for ds in _KNOWN_DATASETS:
        if re.search(r"\b" + re.escape(ds) + r"\b", text, re.IGNORECASE):
            found.setdefault(ds.lower(), ds)

    # 2. Contextual pattern
    for m in _DATASET_CONTEXT_PATTERN.finditer(text):
        name = m.group(1).strip().rstrip(".,;:")
        if len(name) > 2:
            found.setdefault(name.lower(), name)

    return list(found.values())


# ────────────────────────── Combined Extractor ───────────────────────


def extract_all(text: str) -> dict[str, list[str]]:
    """
    Extract all semantic information from paper text.

    Args:
        text: Full text or section text.

    Returns:
        dict with keys: ``claims``, ``datasets``.
    """
    return {
        "claims": extract_claims(text),
        "datasets": extract_datasets(text),
    }


# ────────────────────────── Example Usage ────────────────────────────

if __name__ == "__main__":
    sample = (
        "We show that our Transformer model outperforms all previous "
        "approaches on the WMT 2014 English-to-German translation task. "
        "Our method achieves a BLEU score of 28.4, a 2.0 improvement "
        "over the previous state-of-the-art. The model was trained on "
        "the WMT dataset and evaluated on GLUE and SQuAD benchmarks. "
        "Results indicate significantly better performance than RNNs."
    )
    info = extract_all(sample)
    print("Claims:")
    for c in info["claims"]:
        print(f"  - {c}")
    print("\nDatasets:")
    for d in info["datasets"]:
        print(f"  - {d}")
