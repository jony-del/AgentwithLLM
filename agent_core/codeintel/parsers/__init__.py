"""Parser registry for structural code extraction.

Python stays on the stdlib ``ast`` extractor (richest semantics). Other indexed
languages route to the optional tree-sitter extractor when its wheels are
installed, and silently degrade to text-only indexing otherwise — the caller
never has to know which path produced the facts.
"""

from __future__ import annotations

from agent_core.codeintel.parsers.treesitter import (
    grammar_available,
    structured_languages,
    treesitter_fingerprint,
    treesitter_structure,
)

__all__ = [
    "grammar_available",
    "structured_languages",
    "treesitter_fingerprint",
    "treesitter_structure",
]
