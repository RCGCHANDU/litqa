"""
Module 4 — Reasoning Engine
============================
Citation-aware answer generation using a local LLM (llama-cpp-python).
Retrieves relevant context from the knowledge base, builds a grounded
prompt, and produces answers with inline citations.

Dependencies:
    pip install llama-cpp-python

Usage:
    from reasoning_engine import ReasoningEngine
    engine = ReasoningEngine()
    answer = engine.answer("What is self-attention?", search_results)
    print(answer)
"""

from __future__ import annotations

import textwrap
from typing import Any, Optional

import config


# ──────────────────────── Prompt Templates ───────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""\
    You are a research assistant that answers questions about computer science
    papers. You must ground every claim in the provided source excerpts.

    Rules:
    1. Use inline citations like [1], [2], etc. to reference sources.
    2. If the sources do not contain enough information, say so explicitly.
    3. After your answer, list all cited sources under a "References" heading.
    4. Be concise and precise.
""")

USER_PROMPT_TEMPLATE = textwrap.dedent("""\
    Below are excerpts from research papers, each labelled with a source number.
    Use ONLY these sources to answer the question.

    {context}

    Question: {question}

    Provide a well-structured answer with inline citations [1], [2], etc.
    End with a "References" section listing each source.
""")


# ──────────────────────── Helper Functions ───────────────────────────


def format_context(results: list[dict[str, Any]]) -> str:
    """
    Format search results into a numbered context block for the LLM prompt.

    Args:
        results: List of search result dicts (from KnowledgeBase.search).

    Returns:
        Formatted string with numbered source excerpts.
    """
    blocks: list[str] = []
    for i, r in enumerate(results, 1):
        header = f"[{i}] {r.get('title', 'Unknown')} ({r.get('year', 'n.d.')})"
        if r.get("authors"):
            header += f" — {r['authors']}"
        blocks.append(f"{header}\n{r.get('chunk_text', '')}\n")
    return "\n".join(blocks)


def format_references(results: list[dict[str, Any]]) -> str:
    """
    Build a references list from search results.

    Args:
        results: List of search result dicts.

    Returns:
        Human-readable references block.
    """
    lines: list[str] = []
    for i, r in enumerate(results, 1):
        ref = f"[{i}] {r.get('title', 'Unknown')}"
        parts: list[str] = []
        if r.get("authors"):
            parts.append(r["authors"])
        if r.get("year"):
            parts.append(str(r["year"]))
        if r.get("venue"):
            parts.append(r["venue"])
        if parts:
            ref += f" ({', '.join(parts)})"
        if r.get("score") is not None:
            ref += f"  [relevance: {r['score']:.4f}]"
        lines.append(ref)
    return "\n".join(lines)


# ──────────────────────── ReasoningEngine Class ──────────────────────


class ReasoningEngine:
    """
    Generates citation-aware answers using a local GGUF LLM.

    The engine accepts pre-retrieved search results, builds a grounded
    prompt, and calls the LLM for generation.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_gpu_layers: int = config.LLM_N_GPU_LAYERS,
        context_length: int = config.LLM_CONTEXT_LENGTH,
    ):
        """
        Load the LLM.

        Args:
            model_path:     Path to the GGUF model file.
            n_gpu_layers:   Layers to offload to GPU.
            context_length: Context window size.
        """
        self.model_path = model_path or config.LLM_MODEL_PATH
        self.n_gpu_layers = n_gpu_layers
        self.context_length = context_length
        self._llm = None  # lazy-loaded

    def _get_llm(self):
        """Lazy-load the LLM on first call."""
        if self._llm is None:
            import sys
            from pathlib import Path

            model = Path(self.model_path)
            if not model.is_file():
                raise FileNotFoundError(
                    f"Model file not found: {self.model_path}\n"
                    f"Download a GGUF model and place it at that path, or set LLM_MODEL_PATH."
                )

            from llama_cpp import Llama

            gpu_layers = self.n_gpu_layers
            try:
                self._llm = Llama(
                    model_path=self.model_path,
                    n_ctx=self.context_length,
                    n_gpu_layers=gpu_layers,
                    verbose=False,
                )
                device_label = f"GPU ({gpu_layers} layers)" if gpu_layers > 0 else "CPU"
            except Exception as exc:
                if gpu_layers > 0:
                    print(
                        f"⚠ GPU loading failed ({exc}), falling back to CPU.",
                        file=sys.stderr,
                    )
                    gpu_layers = 0
                    self._llm = Llama(
                        model_path=self.model_path,
                        n_ctx=self.context_length,
                        n_gpu_layers=0,
                        verbose=False,
                    )
                    device_label = "CPU (fallback)"
                else:
                    raise

            size_mb = model.stat().st_size / (1024 * 1024)
            print(
                f"Model loaded: {model.name} ({size_mb:.0f} MB) on {device_label}",
                file=sys.stderr,
            )
        return self._llm

    def answer(
        self,
        question: str,
        search_results: list[dict[str, Any]],
        max_tokens: int = config.LLM_MAX_TOKENS,
        temperature: float = config.LLM_TEMPERATURE,
    ) -> str:
        """
        Generate a citation-aware answer.

        Args:
            question:        The user's natural-language question.
            search_results:  Ranked list of dicts from
                             KnowledgeBase.search().
            max_tokens:      Maximum tokens to generate.
            temperature:     Sampling temperature.

        Returns:
            The full answer string with inline citations and a
            references section.
        """
        if not search_results:
            return (
                "No relevant sources were found in the knowledge base. "
                "Please ingest some papers first."
            )

        context = format_context(search_results)
        user_msg = USER_PROMPT_TEMPLATE.format(
            context=context, question=question
        )

        llm = self._get_llm()
        response = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )

        answer_text: str = response["choices"][0]["message"]["content"]  # type: ignore[index]

        # Append a machine-generated references block if the LLM didn't
        # already include one.
        if "references" not in answer_text.lower():
            answer_text += "\n\nReferences:\n" + format_references(search_results)

        return answer_text.strip()

    def build_prompt(
        self,
        question: str,
        search_results: list[dict[str, Any]],
    ) -> tuple[str, str]:
        """
        Expose the generated prompt (useful for debugging / testing).

        Returns:
            (system_prompt, user_prompt) tuple.
        """
        context = format_context(search_results)
        user_msg = USER_PROMPT_TEMPLATE.format(
            context=context, question=question
        )
        return SYSTEM_PROMPT, user_msg


# ────────────────────────── Example Usage ────────────────────────────

if __name__ == "__main__":
    # Quick prompt inspection (does NOT require a model file).
    dummy_results = [
        {
            "title": "Attention Is All You Need",
            "authors": "Vaswani et al.",
            "year": 2017,
            "venue": "NeurIPS",
            "chunk_text": "The Transformer relies on self-attention to draw global dependencies.",
            "score": 0.92,
            "paper_id": 1,
        },
        {
            "title": "BERT: Pre-training of Deep Bidirectional Transformers",
            "authors": "Devlin et al.",
            "year": 2019,
            "venue": "NAACL",
            "chunk_text": "BERT uses a masked language model objective for pre-training.",
            "score": 0.85,
            "paper_id": 2,
        },
    ]
    engine = ReasoningEngine.__new__(ReasoningEngine)  # skip __init__
    sys_p, usr_p = ReasoningEngine.build_prompt(engine, "How does self-attention work?", dummy_results)
    print("=== SYSTEM PROMPT ===")
    print(sys_p)
    print("\n=== USER PROMPT ===")
    print(usr_p)
    print("\n=== REFERENCES ===")
    print(format_references(dummy_results))
