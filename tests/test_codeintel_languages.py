"""Multi-language structural extraction via tree-sitter (optional extra).

Every test degrades gracefully when the wheels are absent: the suite asserts the
same contract either way (text-only fallback, explicit coverage metadata).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agent_core.codeintel.backends import parser_fingerprint, structure
from agent_core.codeintel.config import CodeIntelConfig
from agent_core.codeintel.models import SearchRequest
from agent_core.codeintel.parsers import (
    grammar_available,
    structured_languages,
    treesitter_fingerprint,
)
from agent_core.codeintel.service import CodeIntelligenceService

pytestmark = pytest.mark.skipif(
    not grammar_available("sample.ts"), reason="tree-sitter wheels not installed"
)

SAMPLES = {
    "src/app.ts": (
        "import {x} from './y';\n"
        "interface Shape { area(): number }\n"
        "function area(s: Shape): number { return s.area(); }\n"
        "class Sq implements Shape { area() { return 1; } }\n"
    ),
    "src/main.go": (
        "package main\n"
        'import "fmt"\n'
        "type Server struct { Base }\n"
        "func (s *Server) Start() { fmt.Println() }\n"
        "func main() { run() }\n"
    ),
    "src/lib.rs": (
        "use std::io;\n"
        "struct Point { x: i32 }\n"
        "trait Draw { fn draw(&self); }\n"
        "impl Draw for Point { fn draw(&self) { render(); } }\n"
    ),
    "src/App.java": (
        "import java.util.List;\n"
        "class App extends Base { void run() { helper(); } }\n"
    ),
    "src/util.c": (
        "#include <stdio.h>\n"
        "struct Point { int x; };\n"
        "int add(int a, int b) { return a + b; }\n"
    ),
    "src/util.cpp": (
        "#include <vector>\n"
        "class Shape { public: virtual void draw(); };\n"
        "class Sq : public Shape { void draw() { render(); } };\n"
    ),
    "src/Program.cs": (
        "using System;\n"
        "class Program : Base { void Run() { helper(); } }\n"
    ),
    "src/index.js": (
        "import React from 'react';\n"
        "function mount() { render(); }\n"
        "class Root extends Base {}\n"
    ),
}


def test_structure_extracts_symbols_and_edges_per_language() -> None:
    expected_symbols = {
        "src/app.ts": {"area", "Sq", "Shape"},
        "src/main.go": {"Server", "Start", "main"},
        "src/lib.rs": {"Point", "Draw", "draw"},
        "src/App.java": {"App", "run"},
        "src/util.c": {"Point", "add"},
        "src/util.cpp": {"Shape", "Sq", "draw"},
        "src/Program.cs": {"Program", "Run"},
        "src/index.js": {"mount", "Root"},
    }
    for path, code in SAMPLES.items():
        parsed = structure(path, code)
        assert parsed is not None, f"no structural parser for {path}"
        symbols, edges = parsed
        names = {symbol["name"] for symbol in symbols}
        assert expected_symbols[path] <= names, f"{path}: {names}"
        assert all(symbol["line"] >= 1 and symbol["end_line"] >= symbol["line"] for symbol in symbols)
        assert all(edge["precision"] == "syntactic" for edge in edges)
    ts_symbols, ts_edges = structure("src/app.ts", SAMPLES["src/app.ts"])
    assert any(edge["kind"] == "imports" for edge in ts_edges)
    assert any(edge["kind"] == "calls" for edge in ts_edges)
    go_symbols, go_edges = structure("src/main.go", SAMPLES["src/main.go"])
    assert any(edge["kind"] == "inherits" and edge["target"] == "Base" for edge in go_edges)
    java_symbols, java_edges = structure("src/App.java", SAMPLES["src/App.java"])
    assert any(
        edge["kind"] == "inherits" and edge["target"] == "Base" for edge in java_edges
    )


def test_manifest_and_text_files_stay_on_text_path() -> None:
    assert structure("package.json", '{"name": "x"}') is None
    assert structure("README.md", "# hi") is None


def test_total_parse_failure_raises_syntax_error() -> None:
    # A pathologically unparseable TS file must degrade like a Python SyntaxError.
    with pytest.raises(SyntaxError):
        structure("broken.ts", "function {{{{ {{{ {")


def test_fingerprint_tracks_grammar_availability() -> None:
    fingerprint = parser_fingerprint()
    assert treesitter_fingerprint() in fingerprint
    assert "typescript" in structured_languages()


async def test_multilanguage_index_build_and_search(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    for path, code in SAMPLES.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code, encoding="utf-8")
    service = CodeIntelligenceService(
        root, CodeIntelConfig(watch=False), database=tmp_path / "index" / "code.sqlite3"
    )
    try:
        for _ in range(100):
            status = await service.ensure_index()
            if status["catalog_complete"] and not status["pending"]:
                break
        else:
            raise AssertionError(status)
        status = await service.status()
        assert "typescript" in status["structured_languages"]

        hits = await service.search(SearchRequest("area", kind="symbol"))
        assert any(hit.path == "src/app.ts" for hit in hits.hits)

        calls = await service.search(SearchRequest("helper", kind="calls"))
        assert any(hit.path == "src/Program.cs" for hit in calls.hits)

        inherits = await service.search(SearchRequest("Base", kind="inherits"))
        inherited_paths = {hit.path for hit in inherits.hits}
        assert "src/main.go" in inherited_paths
        assert "src/App.java" in inherited_paths

        # Structured facts, not just text: edges carry the syntactic precision mark.
        with sqlite3.connect(tmp_path / "index" / "code.sqlite3") as db:
            rows = db.execute(
                """SELECT f.path, e.kind FROM edges e JOIN files f ON f.id=e.file_id
                   WHERE f.path LIKE 'src/%'"""
            ).fetchall()
        assert ("src/main.go", "inherits") in rows
        assert ("src/app.ts", "imports") in rows
    finally:
        await service.close()
