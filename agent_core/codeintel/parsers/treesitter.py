"""Generic tree-sitter structural extractor for non-Python indexed languages.

One engine plus a compact per-grammar query bundle. Each query yields three kinds
of captures: definitions (``@<kind>.name``), relation expressions (``@calls`` /
``@imports`` / ``@inherits`` — the whole expression node; its source slice becomes
the edge target), and nothing else. Everything grammar-specific lives in
:data:`_GRAMMARS`; the extraction walk is language-agnostic. Output shapes mirror
``backends.python_structure`` so downstream storage never distinguishes the
producer. Precision stays ``"syntactic"`` — no type resolution, like Python.

The module is import-safe without the optional wheels: every public entry point
then degrades (``grammar_available`` → False, ``treesitter_structure`` → None).
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

logger = logging.getLogger(__name__)

_QUERY_VERSION = "ts-queries-v1"

# ---------------------------------------------------------------------------
# Per-grammar query bundles
# ---------------------------------------------------------------------------
# Capture conventions consumed by the engine:
#   @<kind>.name   -> symbol name node; <kind> becomes symbols.kind
#   @calls         -> callee expression node (slice = edge target)
#   @imports       -> imported module/path expression node (slice = edge target)
#   @inherits      -> base/embedded type expression node (slice = edge target)
# Definition end lines and qualified names are derived by walking ancestors, so
# no explicit @*.def captures are needed.

_JS_DEFS = """
(function_declaration name: (identifier) @function.name)
(generator_function_declaration name: (identifier) @function.name)
(method_definition name: (property_identifier) @method.name)
(class_declaration name: (identifier) @class.name)
(variable_declarator name: (identifier) @variable.name
  value: [(arrow_function) (function_expression) (function_declaration)])
(lexical_declaration (variable_declarator name: (identifier) @variable.name
  value: [(arrow_function) (function_expression)]))
"""

_JS_REL = """
(call_expression function: (_) @calls)
(import_statement source: (string) @imports)
(call_expression
  function: (identifier) @_require
  arguments: (arguments (string) @imports)
  (#eq? @_require "require"))
(class_heritage (_) @inherits)
"""

_TS_DEFS = """
(function_declaration name: (identifier) @function.name)
(generator_function_declaration name: (identifier) @function.name)
(method_definition name: (property_identifier) @method.name)
(class_declaration name: (type_identifier) @class.name)
(abstract_class_declaration name: (type_identifier) @class.name)
(variable_declarator name: (identifier) @variable.name
  value: [(arrow_function) (function_expression) (function_declaration)])
(lexical_declaration (variable_declarator name: (identifier) @variable.name
  value: [(arrow_function) (function_expression)]))
(interface_declaration name: (type_identifier) @interface.name)
(type_alias_declaration name: (type_identifier) @type.name)
(enum_declaration name: (identifier) @enum.name)
(method_signature name: (property_identifier) @method.name)
(function_signature name: (identifier) @function.name)
"""

_GO_DEFS = """
(function_declaration name: (identifier) @function.name)
(method_declaration name: (field_identifier) @method.name)
(type_declaration (type_spec name: (type_identifier) @type.name
  type: (struct_type)))
(type_declaration (type_spec name: (type_identifier) @interface.name
  type: (interface_type)))
(type_declaration (type_spec name: (type_identifier) @type.name))
(var_declaration (var_spec name: (identifier) @variable.name))
(const_declaration (const_spec name: (identifier) @constant.name))
"""

_GO_REL = """
(call_expression function: (_) @calls)
(import_spec path: (interpreted_string_literal) @imports)
(struct_type (field_declaration_list (field_declaration !name type: (_) @inherits)))
"""

_RUST_DEFS = """
(function_item name: (identifier) @function.name)
(struct_item name: (type_identifier) @class.name)
(enum_item name: (type_identifier) @enum.name)
(trait_item name: (type_identifier) @trait.name)
(impl_item trait: (type_identifier)? @trait_impl.name)
(const_item name: (identifier) @constant.name)
(static_item name: (identifier) @constant.name)
"""

_RUST_REL = """
(call_expression function: (_) @calls)
(use_declaration argument: (_) @imports)
(impl_item trait: (type_identifier) @inherits)
"""

_JAVA_DEFS = """
(method_declaration name: (identifier) @method.name)
(constructor_declaration name: (identifier) @method.name)
(class_declaration name: (identifier) @class.name)
(interface_declaration name: (identifier) @interface.name)
(enum_declaration name: (identifier) @enum.name)
(record_declaration name: (identifier) @class.name)
(field_declaration declarator: (variable_declarator name: (identifier) @variable.name))
"""

_JAVA_REL = """
(method_invocation name: (_) @calls)
(method_invocation object: (_) @calls)
(import_declaration (_) @imports)
(class_declaration (superclass (_) @inherits))
(class_declaration (super_interfaces (type_list (_) @inherits)))
(interface_declaration (extends_interfaces (type_list (_) @inherits)))
"""

_C_DEFS = """
(function_definition declarator: (function_declarator declarator: (identifier) @function.name))
(struct_specifier name: (type_identifier) @class.name)
(union_specifier name: (type_identifier) @type.name)
(enum_specifier name: (type_identifier) @enum.name)
(type_definition declarator: (type_identifier) @type.name)
(declaration declarator: (init_declarator declarator: (identifier) @variable.name))
"""

_C_REL = """
(call_expression function: (_) @calls)
(preproc_include path: (_) @imports)
"""

_CPP_DEFS = """
(function_definition declarator: (function_declarator declarator: (identifier) @function.name))
(function_definition declarator: (function_declarator declarator: (qualified_identifier name: (identifier) @method.name)))
(field_declaration declarator: (function_declarator declarator: (field_identifier) @method.name))
(class_specifier name: (type_identifier) @class.name)
(struct_specifier name: (type_identifier) @class.name)
(enum_specifier name: (type_identifier) @enum.name)
(declaration declarator: (init_declarator declarator: (identifier) @variable.name))
"""

_CPP_REL = """
(call_expression function: (_) @calls)
(preproc_include path: (_) @imports)
(class_specifier (base_class_clause (_) @inherits))
"""

_CSHARP_DEFS = """
(class_declaration name: (identifier) @class.name)
(interface_declaration name: (identifier) @interface.name)
(struct_declaration name: (identifier) @class.name)
(record_declaration name: (identifier) @class.name)
(enum_declaration name: (identifier) @enum.name)
(method_declaration name: (identifier) @method.name)
(constructor_declaration name: (identifier) @method.name)
(field_declaration (variable_declaration (variable_declarator name: (identifier) @variable.name)))
"""

_CSHARP_REL = """
(invocation_expression function: (_) @calls)
(using_directive (_) @imports)
(class_declaration (base_list (_) @inherits))
(interface_declaration (base_list (_) @inherits))
(struct_declaration (base_list (_) @inherits))
"""


@dataclass(frozen=True, slots=True)
class _Grammar:
    module: str
    factory: str  # attribute on the module returning the capsule/language
    defs_query: str
    rel_query: str
    # Node types that own a name for qualified-name chains, in climb order.
    containers: tuple[str, ...]


_GRAMMARS: dict[str, _Grammar] = {
    "javascript": _Grammar(
        "tree_sitter_javascript", "language", _JS_DEFS, _JS_REL,
        ("function_declaration", "method_definition", "class_declaration", "arrow_function"),
    ),
    "typescript": _Grammar(
        "tree_sitter_typescript", "language_typescript", _TS_DEFS, _JS_REL,
        ("function_declaration", "method_definition", "class_declaration", "arrow_function",
         "interface_declaration"),
    ),
    "tsx": _Grammar(
        "tree_sitter_typescript", "language_tsx", _TS_DEFS, _JS_REL,
        ("function_declaration", "method_definition", "class_declaration", "arrow_function",
         "interface_declaration"),
    ),
    "go": _Grammar(
        "tree_sitter_go", "language", _GO_DEFS, _GO_REL,
        ("function_declaration", "method_declaration", "type_declaration"),
    ),
    "rust": _Grammar(
        "tree_sitter_rust", "language", _RUST_DEFS, _RUST_REL,
        ("function_item", "impl_item", "trait_item", "struct_item", "enum_item", "mod_item"),
    ),
    "java": _Grammar(
        "tree_sitter_java", "language", _JAVA_DEFS, _JAVA_REL,
        ("method_declaration", "constructor_declaration", "class_declaration",
         "interface_declaration", "enum_declaration"),
    ),
    "c": _Grammar(
        "tree_sitter_c", "language", _C_DEFS, _C_REL,
        ("function_definition", "struct_specifier"),
    ),
    "cpp": _Grammar(
        "tree_sitter_cpp", "language", _CPP_DEFS, _CPP_REL,
        ("function_definition", "class_specifier", "struct_specifier", "namespace_definition"),
    ),
    "csharp": _Grammar(
        "tree_sitter_c_sharp", "language", _CSHARP_DEFS, _CSHARP_REL,
        ("method_declaration", "constructor_declaration", "class_declaration",
         "interface_declaration", "struct_declaration", "record_declaration",
         "namespace_declaration"),
    ),
}

_SUFFIX_TO_GRAMMAR = {
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".mts": "typescript", ".cts": "typescript",
    ".go": "go", ".rs": "rust", ".java": "java",
    ".c": "c", ".h": "c",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".cs": "csharp",
}


@dataclass(slots=True)
class TreeSitterResult:
    symbols: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    had_error: bool = False


@dataclass(slots=True)
class _Compiled:
    language: Any
    defs: Any
    rel: Any
    containers: tuple[str, ...]
    version: str


_compile_cache: dict[str, _Compiled | None] = {}


def _load_grammar(key: str) -> _Compiled | None:
    """Import the grammar wheel and compile its queries; None when unavailable."""
    if key in _compile_cache:
        return _compile_cache[key]
    compiled: _Compiled | None = None
    spec = _GRAMMARS[key]
    try:
        from tree_sitter import Language, Parser, Query  # noqa: F401
        import importlib

        module = importlib.import_module(spec.module)
        language = Language(getattr(module, spec.factory)())
        try:
            from importlib.metadata import version as _dist_version

            version = _dist_version(spec.module.replace("_", "-"))
        except Exception:  # noqa: BLE001 - version string is informational only
            version = "unknown"
        compiled = _Compiled(
            language=language,
            defs=Query(language, spec.defs_query),
            rel=Query(language, spec.rel_query),
            containers=spec.containers,
            version=version,
        )
    except Exception as exc:  # noqa: BLE001 - any grammar/query problem degrades
        logger.debug("tree-sitter grammar %s unavailable: %s: %s", key, type(exc).__name__, exc)
    _compile_cache[key] = compiled
    return compiled


def _grammar_key(path: str) -> str | None:
    return _SUFFIX_TO_GRAMMAR.get(PurePosixPath(path).suffix.lower())


def grammar_available(path: str) -> bool:
    """True when a tree-sitter structural parser exists for this file."""
    key = _grammar_key(path)
    return key is not None and _load_grammar(key) is not None


def structured_languages() -> list[str]:
    """Languages with a working structural parser (python always included)."""
    available = [key for key in _GRAMMARS if _load_grammar(key) is not None]
    return ["python", *sorted(available)]


def treesitter_fingerprint() -> str:
    """Version stamp folded into the store's parser fingerprint.

    Installing/removing the extra changes this string, which atomically re-queues
    every file for re-parse (the store's fingerprint-mismatch path). Kept short:
    the full fingerprint is embedded in every symbol hit, and the per-page output
    budget counts those bytes.
    """
    loaded = {key: comp for key in _GRAMMARS if (comp := _load_grammar(key)) is not None}
    if not loaded:
        return "ts-none"
    versions = ",".join(f"{key}@{comp.version}" for key, comp in sorted(loaded.items()))
    digest = hashlib.sha256(f"{_QUERY_VERSION}:{versions}".encode()).hexdigest()[:16]
    return f"ts-{digest}"


def _captures(query: Any, node: Any) -> dict[str, list[Any]]:
    """QueryCursor.captures across binding versions (dict name -> nodes)."""
    try:
        from tree_sitter import QueryCursor

        cursor = QueryCursor(query)
        raw = cursor.captures(node)
    except TypeError:
        raw = query.captures(node)
    if isinstance(raw, dict):
        return raw
    grouped: dict[str, list[Any]] = {}
    for capture_node, name in raw:
        grouped.setdefault(name, []).append(capture_node)
    return grouped


def _node_text(source: bytes, node: Any, limit: int = 160) -> str:
    text = source[node.start_byte : node.end_byte].decode("utf-8", "replace")
    return " ".join(text.split())[:limit]


def _container_name(source: bytes, node: Any) -> str | None:
    """Best-effort name of a container (definition) node for qualified chains."""
    for child in node.children:
        if child.type in {"identifier", "property_identifier", "type_identifier",
                          "field_identifier", "qualified_identifier", "scoped_identifier"}:
            return _node_text(source, child, 80)
    return None


def _enclosing_chain(source: bytes, node: Any, containers: tuple[str, ...]) -> list[str]:
    """Qualified-name chain of enclosing definitions (shallowest first)."""
    chain: list[str] = []
    current = node.parent
    while current is not None:
        if current.type in containers:
            name = _container_name(source, current)
            if name:
                chain.append(name)
        current = current.parent
    return list(reversed(chain))


# Node types that count as a definition body for end-line purposes even though
# they never own a qualified-name chain entry (declaration wrappers).
_END_DEF_EXTRA = (
    "field_declaration",
    "declaration",
    "init_declarator",
    "type_definition",
    "type_spec",
    "var_spec",
    "const_spec",
    "variable_declarator",
)


def _definition_end(node: Any, containers: tuple[str, ...]) -> int:
    """1-based end line of the nearest enclosing definition node."""
    current = node.parent
    while current is not None:
        if current.type in containers or current.type in _END_DEF_EXTRA:
            return int(current.end_point[0]) + 1
        current = current.parent
    return int(node.end_point[0]) + 1


def treesitter_structure(path: str, text: str) -> TreeSitterResult | None:
    """Extract symbols/edges for one file; None when no parser is available.

    Fault-tolerant like every tree-sitter consumer: syntax problems never raise —
    ``had_error`` reports them and the caller decides whether partial facts are
    still worth publishing (they are, unless nothing at all was extracted).
    """
    key = _grammar_key(path)
    if key is None:
        return None
    compiled = _load_grammar(key)
    if compiled is None:
        return None
    from tree_sitter import Parser

    source = text.encode("utf-8")
    parser = Parser(compiled.language)
    tree = parser.parse(source)
    root = tree.root_node
    result = TreeSitterResult(had_error=bool(root.has_error))

    def_nodes = _captures(compiled.defs, root)
    for capture, nodes in sorted(def_nodes.items()):
        kind, _, suffix = capture.partition(".")
        if suffix != "name":
            continue
        for node in nodes:
            name = _node_text(source, node, 80)
            if not name:
                continue
            chain = _enclosing_chain(source, node, compiled.containers)
            qualified = ".".join([*chain, name]) if chain else name
            result.symbols.append(
                {
                    "name": name,
                    "qualified": qualified,
                    "kind": kind,
                    "line": int(node.start_point[0]) + 1,
                    "end_line": _definition_end(node, compiled.containers),
                }
            )

    rel_nodes = _captures(compiled.rel, root)
    for capture, nodes in sorted(rel_nodes.items()):
        if capture.startswith("_"):
            continue
        for node in nodes:
            target = _node_text(source, node)
            if not target:
                continue
            chain = _enclosing_chain(source, node, compiled.containers)
            result.edges.append(
                {
                    "source": ".".join(chain),
                    "target": target,
                    "kind": capture,
                    "line": int(node.start_point[0]) + 1,
                    "precision": "syntactic",
                }
            )
    return result
