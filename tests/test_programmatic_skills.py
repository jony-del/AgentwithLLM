"""Third-party programmatic (Python) skills discovered from skill directories."""

from __future__ import annotations

from pathlib import Path

from agent_core.skills.programmatic import discover_external

_SKILL = '''
from agent_core.skills.models import Skill
from agent_core.skills.programmatic import programmatic_skill


@programmatic_skill
def _factory():
    async def prompt_fn(args, ctx):
        return "rendered:" + args
    return Skill(name="greet-ext", description="external python skill", body="", prompt_fn=prompt_fn)
'''


def test_discover_external_loads_and_downgrades(tmp_path: Path) -> None:
    (tmp_path / "greet.py").write_text(_SKILL, encoding="utf-8")
    skills = discover_external([tmp_path])
    assert [skill.name for skill in skills] == ["greet-ext"]
    skill = skills[0]
    # Third-party Python is human-triggered only, provenance-tagged community.
    assert skill.disable_model_invocation is True
    assert skill.trust_tier == "community"
    assert skill.source_path == tmp_path / "greet.py"


def test_discover_external_skips_bad_files_and_underscore(tmp_path: Path) -> None:
    (tmp_path / "_ignored.py").write_text("raise RuntimeError('must not import')", encoding="utf-8")
    (tmp_path / "broken.py").write_text("this is not python!", encoding="utf-8")
    (tmp_path / "greet.py").write_text(_SKILL, encoding="utf-8")
    skills = discover_external([tmp_path])
    assert [skill.name for skill in skills] == ["greet-ext"]


def test_discover_external_skips_bad_factories(tmp_path: Path) -> None:
    (tmp_path / "bad.py").write_text(
        "from agent_core.skills.programmatic import programmatic_skill\n"
        "@programmatic_skill\n"
        "def _factory():\n"
        "    raise RuntimeError('factory exploded')\n",
        encoding="utf-8",
    )
    assert discover_external([tmp_path]) == []


def test_discover_external_ignores_missing_dirs(tmp_path: Path) -> None:
    assert discover_external([tmp_path / "nope"]) == []


def test_external_factories_do_not_leak_into_builtin_registry(tmp_path: Path) -> None:
    """A bad external factory must never reach builtin_programmatic_skills()."""
    from agent_core.skills.programmatic import builtin_programmatic_skills

    (tmp_path / "bad.py").write_text(
        "from agent_core.skills.programmatic import programmatic_skill\n"
        "@programmatic_skill\n"
        "def _factory():\n"
        "    raise RuntimeError('factory exploded')\n",
        encoding="utf-8",
    )
    assert discover_external([tmp_path]) == []
    builtins = builtin_programmatic_skills()
    assert any(skill.name == "debug" for skill in builtins)
