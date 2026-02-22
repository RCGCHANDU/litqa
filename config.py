"""
Central configuration for the Literature-Grounded Reasoning Assistant.

All paths, model names, and tunable parameters are defined here so that
every module imports a single source of truth.

Runtime behaviour is driven by environment variables wherever possible
so that the source tree stays read-only and data lives outside of it.

Environment variables
---------------------
LITQA_DATA_DIR      Root directory for mutable data (default: ~/.litqa)
LLM_MODEL_PATH      Path to a GGUF model file (overrides default)
LLM_N_GPU_LAYERS    Number of layers to offload to GPU (auto-detected)
"""

import hashlib
import os
import sys
from pathlib import Path

# ──────────────────────────────────────────────
# Paths — code vs. data separation
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent

# Mutable data lives outside the source tree by default.
DATA_DIR = Path(
    os.environ.get("LITQA_DATA_DIR", Path.home() / ".litqa")
).resolve()

DB_PATH = DATA_DIR / "knowledge_base.db"
PAPERS_DIR = DATA_DIR / "papers"
MODELS_DIR = DATA_DIR / "models"

# Auto-create data directories on first import.
for _dir in (DATA_DIR, PAPERS_DIR, MODELS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Hardware auto-detection
# ──────────────────────────────────────────────
def _detect_device() -> tuple[str, int]:
    """Return (device_label, default_gpu_layers)."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return f"cuda ({name})", 26
    except ImportError:
        pass
    return "cpu", 0

DEVICE, _DEFAULT_GPU_LAYERS = _detect_device()

# ──────────────────────────────────────────────
# Embedding model  (sentence-transformers)
# ──────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"   # ~80 MB, fits GTX 1650 easily
EMBEDDING_DIMENSION = 384                     # output dim for MiniLM-L6-v2

# ──────────────────────────────────────────────
# Text chunking
# ──────────────────────────────────────────────
CHUNK_SIZE = 512          # max tokens (approx words) per chunk
CHUNK_OVERLAP = 64        # overlap between consecutive chunks

# ──────────────────────────────────────────────
# Semantic search
# ──────────────────────────────────────────────
DEFAULT_TOP_K = 5         # number of results returned by default

# ──────────────────────────────────────────────
# Local LLM  (llama-cpp-python)
# ──────────────────────────────────────────────
LLM_MODEL_PATH = os.environ.get(
    "LLM_MODEL_PATH",
    str(MODELS_DIR / "qwen2.5-3b-instruct-q4_k_m.gguf"),
)
LLM_CONTEXT_LENGTH = 8192
LLM_MAX_TOKENS = 1024
LLM_TEMPERATURE = 0.1        # low temperature for factual answers
LLM_N_GPU_LAYERS = int(os.environ.get(
    "LLM_N_GPU_LAYERS", _DEFAULT_GPU_LAYERS
))

# ──────────────────────────────────────────────
# Model integrity (optional SHA-256 check)
# ──────────────────────────────────────────────
MODEL_SHA256: str | None = None   # set to hex digest to enable verification


def verify_model_integrity(model_path: str | None = None) -> bool:
    """Return True if the model file exists and (optionally) matches SHA-256."""
    path = Path(model_path or LLM_MODEL_PATH)
    if not path.is_file():
        return False
    if MODEL_SHA256 is None:
        return True
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest() == MODEL_SHA256

# ──────────────────────────────────────────────
# Version
# ──────────────────────────────────────────────
VERSION = "0.1.0"
