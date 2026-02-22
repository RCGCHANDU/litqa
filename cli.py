"""
Module 5 — CLI Interface
=========================
Minimal command-line interface for the Literature-Grounded Reasoning
Assistant.  Subcommands: ``ingest``, ``search``, ``ask``, ``list``, ``status``.

Usage:
    python cli.py ingest papers/sample.pdf
    python cli.py ingest papers/            # ingest entire directory
    python cli.py search "transformer attention"
    python cli.py ask "What are common evaluation benchmarks?"
    python cli.py list                       # list ingested papers
    python cli.py status                     # system diagnostics
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pdf_parser import parse_pdf
from info_extractor import extract_all
from knowledge_base import KnowledgeBase

import config


# ──────────────────────── Subcommands ────────────────────────────────


def cmd_ingest(args: argparse.Namespace) -> None:
    """Ingest one PDF or every PDF in a directory."""
    kb = KnowledgeBase()
    target = Path(args.path)

    if target.is_file():
        pdf_paths = [target]
    elif target.is_dir():
        pdf_paths = sorted(target.glob("*.pdf"))
        if not pdf_paths:
            print(f"No PDF files found in {target}")
            return
    else:
        print(f"Path does not exist: {target}")
        sys.exit(1)

    for pdf_path in pdf_paths:
        print(f"Ingesting: {pdf_path.name} ... ", end="", flush=True)
        try:
            parsed = parse_pdf(str(pdf_path))
            info = extract_all(parsed["raw_text"])
            paper_id = kb.add_paper(
                metadata=parsed["metadata"],
                sections=parsed["sections"],
                claims=info["claims"],
                datasets=info["datasets"],
                raw_text=parsed["raw_text"],
                pdf_path=str(pdf_path),
            )
            meta = parsed["metadata"]
            print(f"OK  (id={paper_id}, title=\"{meta['title'][:60]}\")")
        except Exception as exc:
            print(f"FAILED  ({exc})")

    kb.close()


def cmd_search(args: argparse.Namespace) -> None:
    """Semantic search over the knowledge base."""
    kb = KnowledgeBase()
    results = kb.search(args.query, top_k=args.top_k)
    kb.close()

    if not results:
        print("No results found. Have you ingested any papers?")
        return

    print(f"\nTop {len(results)} results for: \"{args.query}\"\n")
    print("-" * 80)
    for i, r in enumerate(results, 1):
        print(f"[{i}] Score: {r['score']:.4f}")
        print(f"    Paper : {r['title']} ({r.get('year', 'n.d.')})")
        print(f"    Authors: {r.get('authors', 'Unknown')}")
        print(f"    Excerpt: {r['chunk_text'][:200]}...")
        print("-" * 80)


def cmd_ask(args: argparse.Namespace) -> None:
    """Retrieve relevant context and generate a cited answer."""
    # Pre-flight: check model exists before doing the expensive embedding search
    from reasoning_engine import ReasoningEngine

    model_path = args.model or config.LLM_MODEL_PATH
    if not Path(model_path).is_file():
        print(
            f"✗ Model file not found: {model_path}\n"
            f"  Download a GGUF model and place it at that path,\n"
            f"  or set LLM_MODEL_PATH environment variable.",
            file=sys.stderr,
        )
        sys.exit(1)

    kb = KnowledgeBase()
    results = kb.search(args.question, top_k=args.top_k)
    kb.close()

    if not results:
        print("No relevant sources found. Please ingest papers first.")
        return

    print(f"\nRetrieved {len(results)} source(s). Generating answer...\n")

    engine = ReasoningEngine(
        model_path=model_path,
        n_gpu_layers=args.gpu_layers,
    )
    answer = engine.answer(args.question, results)
    print("=" * 80)
    print(answer)
    print("=" * 80)


def cmd_list(args: argparse.Namespace) -> None:
    """List all papers in the knowledge base."""
    kb = KnowledgeBase()
    papers = kb.list_papers()
    kb.close()

    if not papers:
        print("Knowledge base is empty. Use 'ingest' to add papers.")
        return

    print(f"\n{'ID':>4}  {'Year':>6}  Title")
    print("-" * 70)
    for p in papers:
        year = p.get("year") or "n.d."
        print(f"{p['id']:>4}  {str(year):>6}  {p['title'][:58]}")


def cmd_status(args: argparse.Namespace) -> None:
    """Print system diagnostics."""
    import sqlite3
    import platform

    print(f"LitQA v{config.VERSION}")
    print("=" * 50)

    # Python
    print(f"Python:        {platform.python_version()}")
    print(f"Platform:      {platform.system()} {platform.machine()}")

    # Device
    print(f"Device:        {config.DEVICE}")
    print(f"GPU layers:    {config.LLM_N_GPU_LAYERS}")

    # Paths
    print(f"\nData dir:      {config.DATA_DIR}")
    print(f"DB path:       {config.DB_PATH}")
    print(f"Papers dir:    {config.PAPERS_DIR}")
    print(f"Models dir:    {config.MODELS_DIR}")

    # Model
    model = Path(config.LLM_MODEL_PATH)
    if model.is_file():
        size_mb = model.stat().st_size / (1024 * 1024)
        print(f"\nModel:         {model.name} ({size_mb:.0f} MB) ✓")
    else:
        print(f"\nModel:         {config.LLM_MODEL_PATH} ✗ NOT FOUND")

    # Database
    db = Path(str(config.DB_PATH))
    if db.is_file():
        conn = sqlite3.connect(str(db))
        try:
            paper_count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            embed_count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            try:
                version = conn.execute(
                    "SELECT value FROM schema_meta WHERE key = 'schema_version'"
                ).fetchone()
                schema_v = version[0] if version else "unversioned"
            except sqlite3.OperationalError:
                schema_v = "unversioned"
            print(f"\nDatabase:      {paper_count} papers, {embed_count} embeddings")
            print(f"Schema:        v{schema_v}")
        finally:
            conn.close()
    else:
        print(f"\nDatabase:      empty (not yet created)")

    # Papers on disk
    papers_dir = config.PAPERS_DIR
    pdf_count = len(list(papers_dir.glob("*.pdf"))) if papers_dir.is_dir() else 0
    print(f"PDFs on disk:  {pdf_count}")


# ──────────────────────── Argument Parser ────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="litqa",
        description="Literature-Grounded Reasoning Assistant — "
                    "Ingest, search, and query CS research papers.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {config.VERSION}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    p_ingest = sub.add_parser("ingest", help="Ingest a PDF or directory of PDFs")
    p_ingest.add_argument("path", help="Path to a PDF file or directory")

    # search
    p_search = sub.add_parser("search", help="Semantic search over the knowledge base")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("-k", "--top-k", type=int, default=config.DEFAULT_TOP_K,
                          help=f"Number of results (default {config.DEFAULT_TOP_K})")

    # ask
    p_ask = sub.add_parser("ask", help="Ask a question with cited answers")
    p_ask.add_argument("question", help="Natural-language question")
    p_ask.add_argument("-k", "--top-k", type=int, default=config.DEFAULT_TOP_K,
                       help=f"Number of source chunks to retrieve (default {config.DEFAULT_TOP_K})")
    p_ask.add_argument("--model", default=None,
                       help="Path to GGUF model (overrides config)")
    p_ask.add_argument("--gpu-layers", type=int, default=config.LLM_N_GPU_LAYERS,
                       help=f"GPU layers to offload (default {config.LLM_N_GPU_LAYERS})")

    # list
    sub.add_parser("list", help="List all ingested papers")

    # status
    sub.add_parser("status", help="Show system diagnostics")

    return parser


# ──────────────────────── Main ───────────────────────────────────────


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "ingest": cmd_ingest,
        "search": cmd_search,
        "ask": cmd_ask,
        "list": cmd_list,
        "status": cmd_status,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
