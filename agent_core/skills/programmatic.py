"""Programmatic (Python-defined) skills, mirroring the reference's ``getPromptForCommand``.

A markdown skill renders a static body; a *programmatic* skill computes its prompt at
invocation time from the user args plus a read-only :class:`SkillPromptContext` (so it
can read the transcript, recent run log, workspace, etc.). These register themselves with
``@programmatic_skill`` exactly the way built-in tools use ``@builtin_tool`` — discovery
imports the modules so the decorators fire, then ``builtin_programmatic_skills()`` builds
the :class:`Skill` instances. Adding one is just dropping a decorated factory into a
module in this package; no wiring elsewhere.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_core.skills.models import Skill

# A factory returns a fully-built Skill (with its ``prompt_fn`` set). Factories — not
# Skill instances — are registered so a skill is rebuilt fresh each time the registry is
# constructed (no shared mutable state across agents).
SkillFactory = Callable[[], Skill]

_PROGRAMMATIC: list[SkillFactory] = []
_discovered = False


@dataclass(slots=True)
class SkillPromptContext:
    """Read-only context handed to a programmatic skill's ``prompt_fn``.

    ``session`` is the live :class:`~agent_core.session.SessionContext`; ``transcript``
    is the resumable transcript store (or ``None``); ``run_dir``/``run_id`` locate the
    current run's JSONL event log. Typed ``Any`` to avoid import cycles into the agent.
    """

    workspace: Path
    session: Any = None
    transcript: Any = None
    run_dir: str = "runs"
    run_id: str = ""

    @classmethod
    def from_session(cls, session: Any, *, transcript: Any = None) -> "SkillPromptContext":
        """Build a context from a live ``SessionContext`` (uniform across call paths)."""
        return cls(
            workspace=getattr(session, "workspace", Path.cwd()),
            session=session,
            transcript=transcript,
            run_dir=getattr(session, "run_dir", "runs"),
            run_id=getattr(session, "run_id", ""),
        )


def programmatic_skill(factory: SkillFactory) -> SkillFactory:
    """Register a ``() -> Skill`` factory as a built-in programmatic skill."""
    _PROGRAMMATIC.append(factory)
    return factory


def discover() -> None:
    """Import every submodule of this package so all ``@programmatic_skill`` decorators run.

    Idempotent and import-once (the guard flips before the loop so a module re-entering
    discovery during its own import can't recurse), mirroring ``tools.catalog.discover``.
    """
    global _discovered
    if _discovered:
        return
    _discovered = True
    package = __name__.rsplit(".", 1)[0]  # "agent_core.skills"
    for info in pkgutil.iter_modules([str(Path(__file__).parent)]):
        # Only the builtin-skill modules define factories; importing the rest is harmless
        # but we scope to the known module to avoid importing unrelated siblings early.
        if info.name == "builtin_programmatic":
            importlib.import_module(f"{package}.{info.name}")


def builtin_programmatic_skills() -> list[Skill]:
    """Build all registered programmatic skills (triggers discovery on first call)."""
    discover()
    return [factory() for factory in _PROGRAMMATIC]


def discover_external(dirs: list[Path]) -> list[Skill]:
    """Load third-party programmatic skills from plain skill directories.

    A ``<name>.py`` file in any listed directory is imported in isolation; every
    factory it registers with ``@programmatic_skill`` becomes a skill with
    ``disable_model_invocation`` forced on and ``trust_tier="community"`` —
    third-party Python never runs on the model's initiative. Import failures are
    logged and skipped (a bad skill file degrades, never sinks loading).
    """
    import importlib.util
    import logging
    from dataclasses import replace

    logger = logging.getLogger(__name__)
    skills: list[Skill] = []
    for directory in dirs:
        try:
            candidates = sorted(directory.glob("*.py")) if directory.is_dir() else []
        except OSError:
            continue
        for path in candidates:
            if path.name.startswith("_"):
                continue
            before = len(_PROGRAMMATIC)
            try:
                module_name = f"agent_core_external_skill_{path.stem}_{abs(hash(path)) & 0xFFFF:x}"
                spec = importlib.util.spec_from_file_location(module_name, path)
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            except Exception:  # noqa: BLE001 - one bad skill file never sinks loading
                logger.warning("programmatic skill %s failed to import", path, exc_info=True)
                # Roll back any factories the failed module half-registered.
                del _PROGRAMMATIC[before:]
                continue
            for factory in list(_PROGRAMMATIC[before:]):
                try:
                    skill = factory()
                except Exception:  # noqa: BLE001 - a bad factory is skipped, not fatal
                    logger.warning("programmatic skill factory in %s failed", path, exc_info=True)
                    continue
                skills.append(
                    replace(skill, disable_model_invocation=True, trust_tier="community", source_path=path)
                )
            # External factories are built once here; they must NOT stay in the global
            # registry that builtin_programmatic_skills() serves to every agent.
            del _PROGRAMMATIC[before:]
    return skills
