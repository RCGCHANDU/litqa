# Literature-Grounded Reasoning Assistant

A personal, locally-running assistant for ingesting CS research papers, building a semantic knowledge base, and answering questions with citation-aware reasoning.

## Features

- **PDF Parsing**: Extracts text, metadata (title, authors, year, venue), and sections (abstract, methods, results, etc.) from text-based PDFs.
- **Information Extraction**: Identifies research claims and dataset mentions using heuristic patterns.
- **Semantic Knowledge Base**: SQLite-backed storage with sentence-transformer embeddings for fast cosine-similarity search.
- **Citation-Aware Reasoning**: Uses a local quantized LLM (Qwen 2.5 3B Instruct GGUF) to generate answers grounded in retrieved sources, with inline citations.
- **CLI Interface**: `ingest`, `search`, `ask`, `list`, and `status` commands.
- **Production-Ready**: Deterministic dependencies, data isolation, schema versioning, GPU/CPU auto-detection, and clear diagnostics.

## Requirements

- Python 3.10+
- NVIDIA GPU with ≥ 4 GB VRAM (recommended; CPU-only fallback supported)
- A GGUF model file for the reasoning engine (see below)

## Quick Start

```bash
# 1. Setup (one command)
make setup          # creates venv + installs pinned deps

# 2. For GPU-accelerated inference (recommended)
make setup-cuda     # rebuilds llama-cpp-python with CUDA

# 3. Download a GGUF model (Qwen 2.5 3B Instruct Q4)
mkdir -p ~/.litqa/models
# Download from https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF
# Place the .gguf file in ~/.litqa/models/qwen2.5-3b-instruct-q4_k_m.gguf

# 4. Check everything is set up
source venv/bin/activate
python cli.py status
```

## Usage

```bash
# Ingest a single PDF
python cli.py ingest papers/attention.pdf

# Ingest all PDFs in a directory
python cli.py ingest ~/my-papers/

# List ingested papers
python cli.py list

# Semantic search
python cli.py search "self-attention mechanism"

# Ask a question (retrieves context + generates cited answer)
python cli.py ask "What datasets are used to evaluate transformers?"

# Use a specific model file
python cli.py ask "How does BERT work?" --model /path/to/model.gguf

# System diagnostics
python cli.py status

# Version
python cli.py --version
```

## Configuration

All settings are controlled via environment variables:

| Variable | Default | Description |
|---|---|---|
| `LITQA_DATA_DIR` | `~/.litqa` | Root directory for DB, models, and papers |
| `LLM_MODEL_PATH` | `~/.litqa/models/qwen2.5-3b-instruct-q4_k_m.gguf` | Path to GGUF model |
| `LLM_N_GPU_LAYERS` | auto-detected (26 if CUDA, 0 if CPU) | GPU layers to offload |

Data directory structure:
```
~/.litqa/
├── knowledge_base.db    # SQLite database (auto-created)
├── models/              # GGUF model files
│   └── qwen2.5-3b-instruct-q4_k_m.gguf
└── papers/              # Ingested PDFs (optional)
```

## Project Structure

```
├── config.py              # Central configuration + hardware detection
├── pdf_parser.py          # PDF text/metadata/section extraction
├── info_extractor.py      # Claim and dataset extraction
├── knowledge_base.py      # SQLite + embeddings + semantic search
├── reasoning_engine.py    # LLM-based citation-aware answering
├── cli.py                 # Command-line interface
├── Makefile               # Build targets (setup, test, clean)
├── requirements.txt       # Pinned runtime dependencies
├── requirements-dev.txt   # Dev dependencies (pytest)
├── .gitignore             # VCS exclusions
└── tests/                 # Unit tests (pytest)
```

## Running Tests

```bash
make test
# or manually:
source venv/bin/activate && python -m pytest tests/ -v
```

Tests use mocked embeddings and LLM calls — no GPU or model download required.

## Limitations (MVP)

- Only text-based PDFs (no OCR).
- Section detection relies on regex heuristics — may miss unusual headings.
- Metadata extraction uses simple first-page heuristics; PDF metadata fields may be empty.
- No figure/table extraction.
