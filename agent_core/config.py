from __future__ import annotations

import os
from functools import lru_cache
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:  # annotation-only imports; runtime imports stay deferred per-resolver
    from agent_core.capabilities import CapabilitiesConfig
    from agent_core.compression import CompressionConfig
    from agent_core.hooks import ExternalHookSpec, HooksConfig, OutputLimitConfig
    from agent_core.mcp.config import MCPConfig
    from agent_core.memory.config import MemoryConfig
    from agent_core.permission_rules import RuleSet
    from agent_core.sandbox import SandboxConfig
    from agent_core.session import SessionRetentionConfig
    from agent_core.skills import SkillsConfig
    from agent_core.tool_use_summary import ToolUseSummaryConfig
    from agent_core.tools.web import WebPolicyConfig
    from agent_core.tool_config import ToolSuiteConfig

_T = TypeVar("_T")


def resolve_snapshot_config(config_file: str | Path = "agent.toml"):
    from agent_core.source_snapshots import SnapshotConfig
    raw = load_agent_toml(config_file).get("snapshots", {})
    table = dict(raw) if isinstance(raw, dict) else {}
    for name in ("max_files", "max_source_bytes", "max_store_bytes", "max_manifest_bytes", "max_manifests", "max_git_output_bytes"):
        env = os.environ.get("AGENT_SNAPSHOTS_" + name.upper())
        if env is not None:
            table[name] = int(env)
    if "AGENT_SNAPSHOTS" in os.environ:
        table["enabled"] = os.environ["AGENT_SNAPSHOTS"].strip().lower() in {"1", "true", "yes", "on"}
    return SnapshotConfig.from_dict(table)


def resolve_codeintel_config(config_file: str | Path = "agent.toml"):
    from agent_core.codeintel.config import CodeIntelConfig
    raw = load_agent_toml(config_file).get("codeintel", {})
    table = dict(raw) if isinstance(raw, dict) else {}
    if "AGENT_CODEINTEL" in os.environ:
        table["enabled"] = os.environ["AGENT_CODEINTEL"].strip().lower() in {"1", "true", "yes", "on"}
    return CodeIntelConfig.from_dict(table)


def coerce_to_type(declared_type: Any, value: Any) -> Any:
    """Coerce a raw (often string) value to a dataclass field's declared type.

    With ``from __future__ import annotations`` a field's ``type`` is its *name* as
    a string (e.g. ``"int"``), so we match on those. Anything we don't recognise is
    passed through untouched.
    """
    if declared_type in ("bool", bool):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if declared_type in ("int", int):
        return int(value)
    if declared_type in ("float", float):
        return float(value)
    return value


def overlay_dataclass(config: _T, data: dict[str, Any] | None) -> _T:
    """Mutate ``config`` in place from a mapping (e.g. a toml table), then return it.

    Unknown keys are ignored and absent fields keep their defaults, so a partial or
    forward-compatible table loads cleanly. Values are coerced to each field's type.
    """
    if not data:
        return config
    valid = {field.name: field.type for field in fields(config)}  # type: ignore[arg-type]
    for key, value in data.items():
        if key in valid:
            setattr(config, key, coerce_to_type(valid[key], value))
    return config


def _strip_inline_comment(value: str) -> str:
    quote: str | None = None
    escaped = False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char in {"'", '"'}:
            if quote == char:
                quote = None
            elif quote is None:
                quote = char
            continue
        if char == "#" and quote is None and (index == 0 or value[index - 1].isspace()):
            return value[:index].rstrip()
    return value.strip()


def _unquote_env_value(value: str) -> str:
    value = _strip_inline_comment(value)
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def load_dotenv(path: str | Path = ".env", *, override: bool = False) -> None:
    env_path = Path(path)
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].lstrip()
        key, separator, value = stripped.partition("=")
        if not separator:
            continue
        key = key.strip()
        # Repository dotenv is application data, never host control-plane input.
        control = key.upper()
        if (control.startswith(("POLARIS_", "AGENT_SANDBOX", "AGENT_TRUST_", "AGENT_PERMISSION",
                                "AGENT_HOOK", "AGENT_VERIFIER_", "LD_", "DYLD_", "GIT_"))
                or control in {"HOME", "USERPROFILE", "PROGRAMDATA", "PATH", "PYTHONPATH", "COMSPEC",
                               "SYSTEMROOT", "XDG_CONFIG_HOME", "APPDATA", "LOCALAPPDATA",
                               "TEMP", "TMP", "TMPDIR", "BASH_ENV", "ENV", "NODE_OPTIONS"}):
            continue
        if not key or (not override and key in os.environ):
            continue
        os.environ[key] = _unquote_env_value(value.strip())


# The conventional in-repo config filename. ONLY this default relative path is treated
# as repo-controlled input (D2 trust policy below); an explicitly passed path was chosen
# by the caller (user/test) and is honored as user-level config.
_REPO_DEFAULT_CONFIG = "agent.toml"

# Per-process cache of the trust-filtered repo config, keyed by (project, mtime, store),
# so the TOFU prompt fires at most once per process even though every resolver re-reads
# the file.
_TRUST_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}


def user_settings_path() -> Path:
    override = os.getenv("POLARIS_SETTINGS_PATH")
    return Path(override).expanduser() if override else Path.home() / ".polaris" / "settings.toml"


# Settings keys containing any of these markers look like credentials; the user
# settings file is plaintext and must never hold them (they belong to the
# environment or the OS credential store — see agent_core.credentials).
_SECRET_KEY_MARKERS = ("key", "token", "secret", "password")


def write_user_settings(values: dict[str, Any]) -> Path:
    """Merge non-secret scalar settings into the user ``settings.toml``.

    Existing content — comments, tables, unrelated keys — is preserved (tomlkit
    round-trips it); only the supplied top-level keys are added or replaced. The
    file and its parent directories are created when absent, and
    ``POLARIS_SETTINGS_PATH`` is honored through :func:`user_settings_path`.
    Secret-looking keys and non-scalar values are rejected so this writer can
    never become a plaintext credential store.
    """
    import tomlkit

    path = user_settings_path()
    for key, value in values.items():
        if any(marker in key.lower() for marker in _SECRET_KEY_MARKERS):
            raise ValueError(f"refusing to write secret-looking setting {key!r} to {path}")
        if not isinstance(value, (str, bool, int, float)):
            raise ValueError(f"settings value {key!r} must be a scalar, got {type(value).__name__}")
    try:
        document = (
            tomlkit.parse(path.read_text(encoding="utf-8")) if path.exists() else tomlkit.document()
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"cannot update malformed {path}: {exc}") from exc
    for key, value in values.items():
        document[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomlkit.dumps(document), encoding="utf-8")
    return path


@lru_cache(maxsize=8)
def _parse_toml(raw: bytes) -> dict[str, Any]:
    import tomllib
    return tomllib.loads(raw.decode("utf-8"))


def _read_toml(path: Path) -> dict[str, Any]:
    import copy

    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {}
    if len(raw) > 256 * 1024:
        return _parse_toml.__wrapped__(raw)
    return copy.deepcopy(_parse_toml(raw))


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def load_agent_toml(path: str | Path = "agent.toml", *, sandbox_sources: dict[str, str] | None = None) -> dict[str, Any]:
    config_path = Path(path)
    try:
        user = _read_toml(user_settings_path())
    except RuntimeError:
        user = {}
    raw = _read_toml(config_path)
    if str(path) == _REPO_DEFAULT_CONFIG and raw:
        raw = _apply_repo_trust(config_path, raw)
    if config_path.name == "agent.dev.toml":
        project = _read_toml(config_path.with_name("agent.toml"))
        limits = project.get("permissions", {})
        if isinstance(limits, dict):
            raw = _merge_restrictions({"permissions": {
                k: limits[k] for k in ("ask", "deny") if k in limits
            }}, raw)
    local = _local_overlay(config_path)
    if sandbox_sources is not None:
        for label, layer in (("user", user), (config_path.name, raw), ("agent.local.toml", local)):
            table = layer.get("sandbox")
            if isinstance(table, dict):
                for key in ("enabled", "backend", "isolated_checks", "auto_allow_command_if_sandboxed"):
                    if key in table:
                        sandbox_sources[key] = label
    return _merge_restrictions(_merge_restrictions(user, raw), local)


def _merge_restrictions(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """An empty list in a project layer cannot remove inherited restrictions."""
    import copy
    merged = _deep_merge(copy.deepcopy(base), copy.deepcopy(overlay))
    for keys in (("sandbox", "filesystem", "deny_read"), ("sandbox", "filesystem", "deny_write"),
                 ("web", "blocked_domains"), ("permissions", "deny"), ("permissions", "ask")):
        old, new = base, merged
        for key in keys[:-1]:
            if not isinstance(old.get(key), dict):
                break
            if not isinstance(new.get(key), dict):
                raise ValueError(f"invalid configuration table: {key}")
            old, new = old[key], new[key]
        else:
            previous = old.get(keys[-1], [])
            current = new.get(keys[-1], [])
            if previous and isinstance(previous, list):
                if not isinstance(current, list):
                    raise ValueError(f"invalid restriction: {keys[-1]}")
                new[keys[-1]] = list(dict.fromkeys([*previous, *current]))
    return merged


def _local_overlay(config_path: Path) -> dict[str, Any]:
    local = config_path.resolve().parent / "agent.local.toml"
    if config_path.resolve() == local:
        return {}
    raw = _read_toml(local)
    return _apply_repo_trust(local, raw) if raw else {}


def _apply_repo_trust(config_path: Path, raw: dict[str, Any]) -> dict[str, Any]:
    """D2: filter privilege-widening keys of the in-repo agent.toml through TOFU.

    Deny/ask rules and every non-widening table pass through; allow rules, external
    hooks, sandbox relaxations, MCP servers, and autonomous capability sources require
    recorded (or freshly granted)
    user trust — see :mod:`agent_core.trust`. Failures degrade in the strict
    direction: if the policy itself errors, the widening keys are stripped.
    """
    import copy

    from agent_core import trust

    project = config_path.absolute() if config_path.name == "agent.local.toml" else config_path.resolve().parent
    # Cache the full input, not only the time stamp or the widening subset.
    import hashlib
    store = trust.trust_store_path()
    try:
        store_version = hashlib.sha256(store.read_bytes()).hexdigest()
    except OSError:
        store_version = "unavailable"
    key = (str(project), hashlib.sha256(repr(raw).encode()).hexdigest(), f"{store}:{store_version}")
    cached = _TRUST_CACHE.get(key)
    if cached is not None:
        return copy.deepcopy(cached)
    try:
        effective = trust.apply_repo_trust_policy(raw, project=project)
    except Exception as exc:  # noqa: BLE001 - policy failure must not widen privileges
        import logging

        logging.getLogger(__name__).warning(
            "repo-config trust policy failed (%s: %s); stripping widening keys",
            type(exc).__name__, exc,
        )
        trust.note_repo_trust_decision(
            project, "stripped_policy_error", trust.widening_subset(raw)
        )
        effective = trust.strip_widening(raw)
    _TRUST_CACHE[key] = effective
    return copy.deepcopy(effective)


def resolve_config(
    cli_values: dict[str, Any],
    config_file: str | Path = "agent.toml",
    env_file: str | Path = ".env",
) -> dict[str, Any]:
    load_dotenv(env_file)
    file_values = load_agent_toml(config_file)
    defaults = {
        "model": "claude-opus-4-8",
        "permission": "default",
        "provider": "claude",
        "effort": "high",
    }
    env_values = {
        "model": os.getenv("AGENT_MODEL"),
        "permission": os.getenv("AGENT_PERMISSION"),
        "provider": os.getenv("AGENT_PROVIDER"),
        "effort": os.getenv("AGENT_EFFORT"),
    }
    # Only scalar settings are merged here; the ``[memory]`` table is resolved
    # separately (see resolve_memory_config) so its nested fields don't collide
    # with the flat keys above.
    scalar_file_values = {key: value for key, value in file_values.items() if not isinstance(value, dict)}
    merged = {**defaults, **scalar_file_values}
    merged.update({key: value for key, value in env_values.items() if value is not None})
    merged.update({key: value for key, value in cli_values.items() if value is not None})
    from agent_core.permission_types import parse_permission_mode

    merged["permission"] = parse_permission_mode(str(merged["permission"])).value
    return merged


def resolve_memory_config(cli_enabled: bool | None, config_file: str | Path = "agent.toml") -> "MemoryConfig":
    """Resolve a :class:`MemoryConfig` from, lowest to highest priority:
    defaults → ``[memory]`` toml table → ``AGENT_MEMORY`` env → ``--memory`` CLI flag.

    Only ``enabled`` is overridable by env/CLI; the numeric tunables live in toml.
    """
    from agent_core.memory.config import MemoryConfig

    table = load_agent_toml(config_file).get("memory")
    config = MemoryConfig.from_dict(table if isinstance(table, dict) else None)
    path = Path(config_file)
    # A checked-out repository must not redirect private memory IO, including via
    # the built-in relative default. Only the explicitly local config variant is
    # treated as a trusted path source; direct MemoryConfig construction remains an
    # application/test injection seam.
    if isinstance(table, dict):
        config.dir_trusted = path.name == "agent.local.toml"

    env = os.getenv("AGENT_MEMORY")
    if env is not None:
        config.enabled = env.strip().lower() in {"1", "true", "yes", "on"}
    if cli_enabled is not None:
        config.enabled = cli_enabled
    env_dir = os.getenv("AGENT_MEMORY_DIR")
    if env_dir:
        config.dir = env_dir
        config.dir_trusted = True
    return config


def resolve_web_config(config_file: str | Path = "agent.toml") -> "WebPolicyConfig":
    """Resolve the ``[web]`` outbound domain policy (decision D10).

    ``blocked_domains`` tightens and always applies; ``allowed_domains`` from an
    in-repo file is a privilege-widening key filtered through the TOFU trust policy
    (``load_agent_toml`` applies it before this function sees the table).
    """
    from agent_core.tools.web import WebPolicyConfig

    table = load_agent_toml(config_file).get("web")
    return WebPolicyConfig.from_dict(table if isinstance(table, dict) else None)


def resolve_tool_suite_config(config_file: str | Path = "agent.toml") -> "ToolSuiteConfig":
    """Resolve the nested ``[tools]`` lifecycle/capability configuration."""
    from agent_core.tool_config import ToolSuiteConfig

    table = load_agent_toml(config_file).get("tools")
    return ToolSuiteConfig.from_dict(table if isinstance(table, dict) else None)


def resolve_output_config(config_file: str | Path = "agent.toml") -> "OutputLimitConfig":
    """Resolve the tool-output truncation limits from the ``[output]`` toml table."""
    from agent_core.hooks import OutputLimitConfig

    table = load_agent_toml(config_file).get("output")
    return OutputLimitConfig.from_dict(table if isinstance(table, dict) else None)


def resolve_task_config(config_file: str | Path = "agent.toml") -> dict[str, str]:
    """Resolve the ``[task]`` toml table (durable task execution knobs).

    ``scheduler_mode``: off (default; model drives plan steps per turn),
    advisory (execute_plan may report ready steps/batches), auto (it may also
    execute non-overlapping steps in worktree-isolated sub-agents and merge).
    """
    table = load_agent_toml(config_file).get("task")
    mode = str(table.get("scheduler_mode", "off")) if isinstance(table, dict) else "off"
    return {"scheduler_mode": mode if mode in {"off", "advisory", "auto"} else "off"}


def resolve_tool_use_summary_config(
    config_file: str | Path = "agent.toml",
) -> "ToolUseSummaryConfig":
    """Resolve the tool-use progress-label settings from the ``[tool_use_summary]`` toml table."""
    from agent_core.tool_use_summary import ToolUseSummaryConfig

    table = load_agent_toml(config_file).get("tool_use_summary")
    return ToolUseSummaryConfig.from_dict(table if isinstance(table, dict) else None)


def resolve_concurrency_config(config_file: str | Path = "agent.toml") -> dict[str, Any]:
    """Resolve concurrency settings from ``[concurrency]``, then env, then CLI.

    Covers both resource-level tool scheduling (``parallel_tools`` /
    ``max_tool_workers``) and the shared LLM API-call gate (``max_api_concurrency`` /
    ``api_rate_limit_per_min``). Precedence: defaults → ``agent.toml`` → env
    (``AGENT_MAX_API_CONCURRENCY`` / ``AGENT_API_RATE_LIMIT``). CLI flags, when given,
    are layered on by the caller.
    """
    table = load_agent_toml(config_file).get("concurrency")
    values = {
        "parallel_tools": True,
        "max_tool_workers": 4,
        "streaming_tool_execution": True,
        "max_api_concurrency": 8,
        "api_rate_limit_per_min": 0,
    }
    if isinstance(table, dict):
        if "parallel_tools" in table:
            values["parallel_tools"] = coerce_to_type(bool, table["parallel_tools"])
        if "max_tool_workers" in table:
            values["max_tool_workers"] = max(1, coerce_to_type(int, table["max_tool_workers"]))
        if "streaming_tool_execution" in table:
            values["streaming_tool_execution"] = coerce_to_type(
                bool, table["streaming_tool_execution"]
            )
        if "max_api_concurrency" in table:
            values["max_api_concurrency"] = max(1, coerce_to_type(int, table["max_api_concurrency"]))
        if "api_rate_limit_per_min" in table:
            values["api_rate_limit_per_min"] = max(0, coerce_to_type(int, table["api_rate_limit_per_min"]))

    env_concurrency = os.getenv("AGENT_MAX_API_CONCURRENCY")
    if env_concurrency is not None:
        values["max_api_concurrency"] = max(1, coerce_to_type(int, env_concurrency))
    env_rate = os.getenv("AGENT_API_RATE_LIMIT")
    if env_rate is not None:
        values["api_rate_limit_per_min"] = max(0, coerce_to_type(int, env_rate))
    return values


def resolve_limits_config(config_file: str | Path = "agent.toml") -> dict[str, Any]:
    """Resolve the run-level safety limits from ``[limits]``, then env.

    Covers the wall-clock deadline and optional hard step cap that bound a whole
    ``ReActAgent.run()`` (the fan-out shares one wall budget). Precedence:
    defaults → ``agent.toml`` → env (``AGENT_MAX_WALL_SECONDS`` / ``AGENT_MAX_STEPS``).
    CLI flags, when given, are layered on by the caller.

    Convention: ``0`` (or absent) means *disabled* for ``max_wall_seconds`` and
    ``max_steps``, surfaced as ``None`` so an uncapped run relies on cooperative
    cancel alone. ``soft_deadline_fraction`` keeps the ``ReActConfig`` default
    unless overridden.
    """

    def _none_if_zero(value: Any) -> Any:
        return None if value is None or value <= 0 else value

    table = load_agent_toml(config_file).get("limits")
    values: dict[str, Any] = {
        "max_wall_seconds": 1800.0,
        "max_steps": None,
        "soft_deadline_fraction": 0.9,
    }
    if isinstance(table, dict):
        if "max_wall_seconds" in table:
            values["max_wall_seconds"] = _none_if_zero(coerce_to_type(float, table["max_wall_seconds"]))
        if "max_steps" in table:
            values["max_steps"] = _none_if_zero(coerce_to_type(int, table["max_steps"]))
        if "soft_deadline_fraction" in table:
            values["soft_deadline_fraction"] = coerce_to_type(float, table["soft_deadline_fraction"])

    env_wall = os.getenv("AGENT_MAX_WALL_SECONDS")
    if env_wall is not None:
        values["max_wall_seconds"] = _none_if_zero(coerce_to_type(float, env_wall))
    env_steps = os.getenv("AGENT_MAX_STEPS")
    if env_steps is not None:
        values["max_steps"] = _none_if_zero(coerce_to_type(int, env_steps))
    return values


def resolve_session_dir(config_file: str | Path = "agent.toml") -> str:
    """Resolve the resumable-transcript root: defaults → ``[session] dir`` → env.

    Precedence ends here; a ``--session-dir`` CLI flag is layered on by the caller.
    ``~`` is left unexpanded (the transcript layer expands it). An empty string
    disables session persistence — useful for tests and ``--no-session-persistence``.
    """
    value = "~/.polaris/projects"
    table = load_agent_toml(config_file).get("session")
    if isinstance(table, dict) and "dir" in table:
        value = str(table["dir"])
    env = os.getenv("AGENT_SESSION_DIR")
    if env is not None:
        value = env
    return value


def resolve_session_retention_config(
    config_file: str | Path = "agent.toml",
) -> "SessionRetentionConfig":
    from agent_core.session import SessionRetentionConfig

    table = load_agent_toml(config_file).get("session")
    retention = table.get("retention") if isinstance(table, dict) else None
    return SessionRetentionConfig.from_dict(
        retention if isinstance(retention, dict) else None
    )


def resolve_persist_compaction_boundary(config_file: str | Path = "agent.toml") -> bool:
    """Whether a compaction fold writes a compact boundary into the transcript.

    Precedence: default ``True`` → ``[session] persist_compaction_boundary`` →
    ``AGENT_PERSIST_COMPACT_BOUNDARY`` env. ``False`` keeps the transcript a faithful
    full record (resume reloads everything; the loop re-compacts).
    """
    value = True
    table = load_agent_toml(config_file).get("session")
    if isinstance(table, dict) and "persist_compaction_boundary" in table:
        value = coerce_to_type(bool, table["persist_compaction_boundary"])
    env = os.getenv("AGENT_PERSIST_COMPACT_BOUNDARY")
    if env is not None:
        value = env.strip().lower() in {"1", "true", "yes", "on"}
    return value


def resolve_context_config(config_file: str | Path = "agent.toml") -> dict[str, Any]:
    """Resolve one-time project-context settings from ``[context]``, then env.

    Covers CLAUDE.md project-instruction injection and the git-status snapshot.
    Precedence: defaults → ``agent.toml`` → env. The toggles have a single source of
    truth here (the ``context`` module itself stays env-free): ``AGENT_DISABLE_CLAUDE_MD``
    forces ``project_instructions`` off (mirroring the reference runtime's
    ``CLAUDE_CODE_DISABLE_CLAUDE_MDS``) and ``AGENT_DISABLE_GIT_CONTEXT`` forces
    ``git_context`` off, when truthy.
    """
    table = load_agent_toml(config_file).get("context")
    values: dict[str, Any] = {
        "project_instructions": True,
        "git_aware_revisions": False,
        "git_context": True,
        "claudemd_max_chars": 32000,
    }
    if isinstance(table, dict):
        if "project_instructions" in table:
            values["project_instructions"] = coerce_to_type(bool, table["project_instructions"])
        if "git_aware_revisions" in table:
            values["git_aware_revisions"] = coerce_to_type(bool, table["git_aware_revisions"])
        if "git_context" in table:
            values["git_context"] = coerce_to_type(bool, table["git_context"])
        if "claudemd_max_chars" in table:
            values["claudemd_max_chars"] = max(0, coerce_to_type(int, table["claudemd_max_chars"]))

    disable = os.getenv("AGENT_DISABLE_CLAUDE_MD")
    if disable is not None and coerce_to_type(bool, disable):
        values["project_instructions"] = False
    disable_git = os.getenv("AGENT_DISABLE_GIT_CONTEXT")
    if disable_git is not None and coerce_to_type(bool, disable_git):
        values["git_context"] = False
    return values


def resolve_compression_config(config_file: str | Path = "agent.toml") -> "CompressionConfig":
    """Resolve context-compaction settings from the ``[compression]`` toml table, env.

    Covers the deterministic shrink thresholds and the Track A (LLM summary) knobs.
    Precedence: defaults → ``[compression]`` → env. ``AGENT_DISABLE_LLM_SUMMARY``
    (truthy) forces ``use_llm_summary`` off so a run is pinned to deterministic
    Track B regardless of provider. ``AGENT_AUTOCOMPACT_PCT_OVERRIDE`` (percent of the
    effective window, 0 < p <= 100) lowers the token-based auto-compact threshold for
    testing. Unknown keys in the table are ignored.
    """
    from agent_core.compression import CompressionConfig

    table = load_agent_toml(config_file).get("compression")
    config = overlay_dataclass(CompressionConfig(), table if isinstance(table, dict) else None)
    config.summary_input_max_chars = max(1, int(config.summary_input_max_chars))
    config.summary_total_input_max_chars = max(
        config.summary_input_max_chars, int(config.summary_total_input_max_chars)
    )
    config.summary_max_chunks = max(1, min(32, int(config.summary_max_chunks)))
    config.summary_map_concurrency = min(4, max(1, int(config.summary_map_concurrency)))
    config.summary_map_output_tokens = max(1, int(config.summary_map_output_tokens))
    config.summary_total_output_tokens = max(
        config.summary_map_output_tokens, int(config.summary_total_output_tokens)
    )
    config.summary_output_max_chars = max(256, int(config.summary_output_max_chars))
    config.track_b_max_chars = max(256, int(config.track_b_max_chars))
    config.microcompact_keep_recent_tool_results = max(0, int(config.microcompact_keep_recent_tool_results))
    config.microcompact_idle_keep_recent = max(1, int(config.microcompact_idle_keep_recent))
    if config.microcompact_idle_gap_minutes is not None:
        config.microcompact_idle_gap_minutes = max(0.0, float(config.microcompact_idle_gap_minutes))
    config.tool_results_total_max_chars = max(0, int(config.tool_results_total_max_chars))

    disable = os.getenv("AGENT_DISABLE_LLM_SUMMARY")
    if disable is not None and coerce_to_type(bool, disable):
        config.use_llm_summary = False

    pct = os.getenv("AGENT_AUTOCOMPACT_PCT_OVERRIDE")
    if pct is not None:
        try:
            parsed = float(pct)
        except ValueError:
            parsed = 0.0
        if 0 < parsed <= 100:
            config.autocompact_pct_override = parsed
    return config


def resolve_skills_config(config_file: str | Path = "agent.toml") -> "SkillsConfig":
    """Resolve the skill subsystem settings from the ``[skills]`` toml table, then env.

    Precedence: defaults → ``[skills]`` → ``AGENT_SKILLS`` env (only toggles ``enabled``).
    Skills are an *enabled capability* (default on), discovered and loaded eagerly at
    agent startup. ``AGENT_SKILLS`` truthy/falsey lets a run force them on/off without
    editing toml. Unknown keys in the table are ignored.
    """
    from agent_core.skills import SkillsConfig

    table = load_agent_toml(config_file).get("skills")
    config = SkillsConfig.from_dict(table if isinstance(table, dict) else None)

    env = os.getenv("AGENT_SKILLS")
    if env is not None:
        config.enabled = env.strip().lower() in {"1", "true", "yes", "on"}
    return config


def resolve_capabilities_config(
    config_file: str | Path = "agent.toml",
) -> "CapabilitiesConfig":
    """Resolve model-facing capability discovery and trusted activation policy."""

    from agent_core.capabilities import CapabilitiesConfig

    table = load_agent_toml(config_file).get("capabilities")
    return CapabilitiesConfig.from_dict(table if isinstance(table, dict) else None)


_HOOK_TYPES = frozenset({"command", "http", "prompt", "agent"})


def resolve_hooks_config(config_file: str | Path = "agent.toml") -> "HooksConfig":
    """Resolve the lifecycle-hook subsystem from the ``[hooks]`` toml table, then env.

    Shape::

        [hooks]
        enabled = true
        [hooks.builtin]            # toggles for built-in programmatic hooks
        stop_completion = true
        ...
        [hooks.prompt_validation]  # UserPromptSubmit input firewall (on by default)
        enabled = true
        ...
        [[hooks.external]]         # config-driven external hooks (flat array)
        event = "Stop"
        type = "command"
        command = "..."

    Precedence: defaults → ``[hooks]`` → ``AGENT_HOOKS`` env (only toggles ``enabled``).
    External specs are validated leniently: an entry with an unknown ``event``/``type``
    or a missing required field for its type is dropped (not raised), so a sloppy config
    degrades to fewer hooks instead of crashing construction. Unknown keys are ignored.
    """
    from agent_core.hooks import HookEvent, HooksConfig

    table = load_agent_toml(config_file).get("hooks")
    config = HooksConfig()
    if isinstance(table, dict):
        if "enabled" in table:
            config.enabled = coerce_to_type(bool, table["enabled"])
        builtin = table.get("builtin")
        if isinstance(builtin, dict):
            config.builtin = config.builtin.from_dict(builtin)
        prompt_validation = table.get("prompt_validation")
        if isinstance(prompt_validation, dict):
            config.prompt_validation = config.prompt_validation.from_dict(prompt_validation)
        limits = table.get("limits")
        if isinstance(limits, dict):
            config.limits = config.limits.from_dict(limits)
        external = table.get("external")
        if isinstance(external, list):
            valid_events = {event.value for event in HookEvent}
            for entry in external:
                spec = _parse_external_hook(entry, valid_events)
                if spec is not None:
                    config.external.append(spec)

    env = os.getenv("AGENT_HOOKS")
    if env is not None:
        config.enabled = env.strip().lower() in {"1", "true", "yes", "on"}
    return config


def resolve_verifier_config(config_file: str | Path = "agent.toml"):
    from agent_core.verifier import VerifierConfig
    raw = load_agent_toml(config_file).get("verifier", {})
    table = dict(raw) if isinstance(raw, dict) else {}
    if "AGENT_VERIFIER_MODE" in os.environ:
        table["mode"] = os.environ["AGENT_VERIFIER_MODE"]
    return VerifierConfig.from_dict(table)


def _parse_external_hook(entry: object, valid_events: set[str]) -> "ExternalHookSpec | None":
    """Validate one ``[[hooks.external]]`` entry into an ``ExternalHookSpec`` or ``None``.

    Drops the entry (returns ``None``) when it is not a table, names an unknown event or
    type, or omits the field its type needs (``command``/``url``/``prompt``). This is the
    "degrade, don't crash" guard for untrusted-ish project config.
    """
    from agent_core.hooks import ExternalHookSpec

    if not isinstance(entry, dict):
        return None
    if str(entry.get("decision_mode", "advisory")) not in {"advisory", "gate"}:
        raise ValueError("hook decision_mode must be advisory or gate")
    event = str(entry.get("event", "")).strip()
    hook_type = str(entry.get("type", "")).strip().lower()
    if event not in valid_events or hook_type not in _HOOK_TYPES:
        if entry.get("decision_mode") == "gate":
            raise ValueError("gate hook requires a valid event and type")
        return None
    required = {"command": "command", "http": "url", "prompt": "prompt", "agent": "prompt"}[hook_type]
    if not entry.get(required):
        if entry.get("decision_mode") == "gate":
            raise ValueError("gate hook requires " + required)
        return None
    headers = entry.get("headers")
    timeout_raw = entry.get("timeout", 30.0)
    try:
        timeout = float(timeout_raw)
    except (TypeError, ValueError):
        timeout = 30.0
    # fail_mode is a SECURITY option, so its parse failure degrades in the strict
    # direction: anything that isn't exactly "open" becomes "closed" (a typo on a
    # gate hook must not silently fail open). Absent → "open" for the observational
    # events, but "closed" for the control-path PermissionRequest event (a crashed
    # approval gate must refuse, not wave things through — new gates default closed).
    fail_mode_raw = entry.get("fail_mode")
    if fail_mode_raw is None:
        fail_mode = "closed" if event == "PermissionRequest" or entry.get("decision_mode") == "gate" else "open"
    else:
        fail_mode = "open" if str(fail_mode_raw).strip().lower() == "open" else "closed"
    return ExternalHookSpec(
        event=event,
        type=hook_type,
        matcher=(str(entry["matcher"]) if entry.get("matcher") is not None else None),
        command=(str(entry["command"]) if entry.get("command") is not None else None),
        url=(str(entry["url"]) if entry.get("url") is not None else None),
        prompt=(str(entry["prompt"]) if entry.get("prompt") is not None else None),
        model=(str(entry["model"]) if entry.get("model") is not None else None),
        headers=(dict(headers) if isinstance(headers, dict) else None),
        timeout=max(0.1, timeout),
        fail_mode=fail_mode,
        decision_mode=str(entry.get("decision_mode", "advisory")),
    )


def resolve_sandbox_config(config_file: str | Path = "agent.toml") -> "SandboxConfig":
    """Resolve the OS sandbox settings from the ``[sandbox]`` toml table, then env.

    Precedence: defaults → ``[sandbox]`` (incl. ``[sandbox.network]`` /
    ``[sandbox.filesystem]`` / ``[sandbox.container]`` / ``[sandbox.vm]``) →
    ``AGENT_SANDBOX`` (toggles ``enabled``) / ``AGENT_SANDBOX_FAIL_IF_UNAVAILABLE`` /
    ``AGENT_SANDBOX_BACKEND`` (isolation tier) env. ``--sandbox/--no-sandbox`` and
    ``--sandbox-backend`` CLI flags are layered on by the caller. Disabled by default;
    unknown keys are ignored.
    """
    from agent_core.sandbox import SandboxConfig
    from agent_core.sandbox.config import _normalize_backend

    sources: dict[str, str] = {}
    table = load_agent_toml(config_file, sandbox_sources=sources).get("sandbox")
    config = SandboxConfig.from_dict(table if isinstance(table, dict) else None)

    config.sources = sources
    env = os.getenv("AGENT_SANDBOX")
    if env is not None:
        sources["enabled"] = "AGENT_SANDBOX"
        config.enabled = env.strip().lower() in {"1", "true", "yes", "on"}
    env_fail = os.getenv("AGENT_SANDBOX_FAIL_IF_UNAVAILABLE")
    if env_fail is not None:
        config.fail_if_unavailable = env_fail.strip().lower() in {"1", "true", "yes", "on"}
    env_backend = os.getenv("AGENT_SANDBOX_BACKEND")
    if env_backend is not None:
        sources["backend"] = "AGENT_SANDBOX_BACKEND"
        config.backend = _normalize_backend(env_backend)
    return config


def resolve_permission_rules(config_file: str | Path = "agent.toml") -> "RuleSet":
    """Resolve fine-grained allow/deny/ask rules from the ``[permissions]`` toml table.

    Shape::

        [permissions]
        allow = ["bash(git *)", "read_text_file(/src/**)"]
        deny  = ["bash(rm *)", "web_fetch(domain:evil.example)"]
        ask   = ["bash", "powershell"]

    Unparseable rule strings are dropped (not raised), so a sloppy table degrades to
    fewer rules. CLI ``--allow/--deny/--ask`` rules are layered on by the caller via
    :meth:`RuleSet.merge`. The permission *mode* stays the top-level ``permission`` key.
    """
    from agent_core.permission_rules import RuleSet
    from agent_core.permission_types import PermissionRuleSource

    def _from_table(table: object, source: PermissionRuleSource) -> RuleSet:
        if not isinstance(table, dict):
            return RuleSet()

        def _rules(key: str) -> list[str]:
            value = table.get(key)
            if key in {"deny", "ask"} and key in table and (
                    not isinstance(value, list) or not all(isinstance(v, str) for v in value)):
                raise ValueError(f"permissions.{key} must be a list of rules")
            rules = [str(item) for item in value] if isinstance(value, list) else []
            legacy = [item for item in rules if "run_command" in item]
            if legacy:
                raise ValueError(
                    f"legacy run_command rules are unsupported: {legacy!r}. Split by dialect, "
                    "for example bash(git *) and powershell(Get-ChildItem *)."
                )
            return rules

        return RuleSet.from_lists(
            _rules("allow"), _rules("deny"), _rules("ask"), source=source
        )

    # An explicit config path is user-selected and therefore carries user provenance.
    if str(config_file) != _REPO_DEFAULT_CONFIG:
        return _from_table(
            load_agent_toml(config_file).get("permissions"),
            PermissionRuleSource.USER,
        )

    layered = RuleSet()
    try:
        user_file = Path.home() / ".polaris" / "agent.toml"
    except RuntimeError:
        user_file = Path("__no_user_permission_file__")
    layered = layered.merge(
        _from_table(_read_toml(user_file).get("permissions"), PermissionRuleSource.USER)
    )
    project_raw = _read_toml(Path(config_file))
    if project_raw:
        project_raw = _apply_repo_trust(Path(config_file), project_raw)
    layered = layered.merge(
        _from_table(project_raw.get("permissions"), PermissionRuleSource.PROJECT)
    )
    layered = layered.merge(
        _from_table(
            _local_overlay(Path(config_file)).get(
                "permissions"
            ),
            PermissionRuleSource.LOCAL,
        )
    )
    return layered


def resolve_mcp_config(config_file: str | Path = "agent.toml") -> "MCPConfig":
    """Resolve the MCP servers from the ``[mcp]`` toml table (``[mcp.servers.<name>]``).

    Returns an empty config (no servers) when the table is absent, so MCP stays off and
    the ``mcp`` SDK is never imported unless a server is actually configured.
    """
    from agent_core.mcp.config import MCPConfig

    table = load_agent_toml(config_file).get("mcp")
    return MCPConfig.from_dict(table if isinstance(table, dict) else None)
