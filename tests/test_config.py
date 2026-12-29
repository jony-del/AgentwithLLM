import os
from pathlib import Path

import pytest

from agent_core.config import (
    load_agent_toml,
    load_dotenv,
    resolve_capabilities_config,
    resolve_concurrency_config,
    resolve_config,
    resolve_permission_rules,
    resolve_sandbox_config,
)
from agent_core.permission_types import PermissionRuleSource


def test_load_dotenv_sets_missing_environment_variables(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        """
        # Local agent settings
        ANTHROPIC_API_KEY="test-key"
        AGENT_MODEL=claude-test-model # inline comment
        """,
        encoding="utf-8",
    )

    load_dotenv(env_file)

    assert os.environ["ANTHROPIC_API_KEY"] == "test-key"
    assert os.environ["AGENT_MODEL"] == "claude-test-model"


def test_resolve_capabilities_config_clamps_and_filters_policy_values(tmp_path: Path) -> None:
    config_file = tmp_path / "agent.toml"
    config_file.write_text(
        """
        [capabilities]
        mode = "autonomous-trusted"
        trusted_marketplaces = ["team", "team"]
        require_integrity = true
        auto_components = ["skills", "hooks", "unknown"]
        allowed_hooks = ["review@team:gate"]
        max_results = 999
        marketplace_refresh_ttl_seconds = -1
        """,
        encoding="utf-8",
    )

    config = resolve_capabilities_config(config_file)

    assert config.mode == "autonomous-trusted"
    assert config.trusted_marketplaces == ("team",)
    assert config.auto_components == ("skills", "hooks")
    assert config.allowed_hooks == ("review@team:gate",)
    assert config.max_results == 20
    assert config.marketplace_refresh_ttl_seconds == 0


def test_load_dotenv_does_not_override_existing_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_PROVIDER", "fake")
    env_file = tmp_path / ".env"
    env_file.write_text("AGENT_PROVIDER=claude\n", encoding="utf-8")

    load_dotenv(env_file)

    assert os.environ["AGENT_PROVIDER"] == "fake"


def test_agent_local_toml_outranks_project_and_user(tmp_path: Path, monkeypatch) -> None:
    settings = tmp_path / "settings.toml"
    project = tmp_path / "agent.toml"
    local = tmp_path / "agent.local.toml"
    settings.write_text('model = "user"\n[output]\neffort = "low"\n', encoding="utf-8")
    project.write_text('model = "project"\n[output]\neffort = "medium"\n', encoding="utf-8")
    local.write_text('model = "local"\n[output]\neffort = "high"\n', encoding="utf-8")
    monkeypatch.setenv("POLARIS_SETTINGS_PATH", str(settings))

    # Explicit project selection does not implicitly approve a neighboring overlay.
    from agent_core.trust import TrustStore, fingerprint
    TrustStore().record(local, fingerprint({"model": "local"}))
    loaded = load_agent_toml(project)

    assert loaded["model"] == "local"
    assert loaded["output"]["effort"] == "high"


def test_resolve_config_loads_dotenv_before_reading_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("AGENT_MODEL=claude-from-env-file\n", encoding="utf-8")

    values = resolve_config({"model": None, "permission": None, "provider": None}, env_file=env_file)

    assert values["model"] == "claude-from-env-file"


def test_cli_values_override_dotenv_values(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("AGENT_MODEL=claude-from-env-file\n", encoding="utf-8")

    values = resolve_config(
        {"model": "claude-from-cli", "permission": None, "provider": None},
        env_file=env_file,
    )

    assert values["model"] == "claude-from-cli"


def test_resolve_config_accepts_openai_compat_provider_from_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AGENT_PROVIDER", "openai-compat")
    values = resolve_config(
        {"model": None, "permission": None, "provider": None},
        config_file=tmp_path / "absent.toml",
        env_file=tmp_path / "absent.env",
    )
    assert values["provider"] == "openai-compat"


    config_file = tmp_path / "agent.toml"
    config_file.write_text(
        """
        [concurrency]
        parallel_tools = false
        max_tool_workers = 0
        """,
        encoding="utf-8",
    )

    values = resolve_concurrency_config(config_file)

    assert values == {
        "parallel_tools": False,
        "max_tool_workers": 1,
        "streaming_tool_execution": True,
        "max_api_concurrency": 8,
        "api_rate_limit_per_min": 0,
    }


def test_resolve_sandbox_config_defaults_disabled(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AGENT_SANDBOX", raising=False)
    config = resolve_sandbox_config(tmp_path / "absent.toml")
    assert config.enabled is False


def test_resolve_sandbox_config_from_toml(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AGENT_SANDBOX", raising=False)
    config_file = tmp_path / "agent.toml"
    config_file.write_text(
        """
        [sandbox]
        enabled = true
        excluded_commands = ["bazel:*"]
        [sandbox.filesystem]
        deny_read = ["~/.ssh"]
        [sandbox.network]
        allowed_domains = ["api.example.com"]
        """,
        encoding="utf-8",
    )
    config = resolve_sandbox_config(config_file)
    assert config.enabled is True
    assert config.excluded_commands == ["bazel:*"]
    assert config.filesystem.deny_read == ["~/.ssh"]
    assert config.network.allowed_domains == ["api.example.com"]


def test_resolve_sandbox_config_env_overrides_toml(tmp_path: Path, monkeypatch) -> None:
    config_file = tmp_path / "agent.toml"
    config_file.write_text("[sandbox]\nenabled = false\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_SANDBOX", "true")
    assert resolve_sandbox_config(config_file).enabled is True


def test_resolve_sandbox_config_backend_tables(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AGENT_SANDBOX", raising=False)
    monkeypatch.delenv("AGENT_SANDBOX_BACKEND", raising=False)
    config_file = tmp_path / "agent.toml"
    config_file.write_text(
        """
        [sandbox]
        enabled = true
        backend = "container"
        [sandbox.container]
        runtime = "docker"
        image = "alpine"
        memory = "512m"
        [sandbox.vm]
        provider = "hyperv"
        guest_host = "sandbox-vm"
        reset_each_task = false
        """,
        encoding="utf-8",
    )
    config = resolve_sandbox_config(config_file)
    assert config.backend == "container"
    assert config.container.runtime == "docker"
    assert config.container.image == "alpine"
    assert config.container.memory == "512m"
    assert config.vm.provider == "hyperv"
    assert config.vm.guest_host == "sandbox-vm"
    assert config.vm.reset_each_task is False


def test_podman_autostart_defaults_and_local_override(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / "agent.toml"
    config_file.write_text('[sandbox.container]\nauto_start_machine = false\n', encoding="utf-8")
    config = resolve_sandbox_config(config_file)
    assert config.container.auto_start_machine is False
    assert config.container.podman_machine_name == "podman-machine-default"
    (tmp_path / "agent.local.toml").write_text(
        '[sandbox.container]\nauto_start_machine = true\npodman_machine_name = "my-machine"\n',
        encoding="utf-8",
    )
    from agent_core.trust import TrustStore, fingerprint
    TrustStore().record(tmp_path / "agent.local.toml", fingerprint({
        "sandbox.container.auto_start_machine": True, "sandbox.container.podman_machine_name": "my-machine"}))
    config = resolve_sandbox_config(config_file)
    assert config.container.auto_start_machine is True
    assert config.container.podman_machine_name == "my-machine"


def test_resolve_sandbox_config_backend_env_overrides_and_degrades(tmp_path: Path, monkeypatch) -> None:
    config_file = tmp_path / "agent.toml"
    config_file.write_text('[sandbox]\nbackend = "native"\n', encoding="utf-8")
    monkeypatch.setenv("AGENT_SANDBOX_BACKEND", "vm")
    assert resolve_sandbox_config(config_file).backend == "vm"
    # An unknown backend degrades to "auto" (parse-failure-degrade invariant).
    monkeypatch.setenv("AGENT_SANDBOX_BACKEND", "nonsense")
    assert resolve_sandbox_config(config_file).backend == "auto"


def test_resolve_permission_rules_from_toml(tmp_path: Path) -> None:
    config_file = tmp_path / "agent.toml"
    config_file.write_text(
        """
        [permissions]
        allow = ["bash(git *)"]
        deny = ["bash(rm *)", "bad("]
        """,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid restrictive"):
        resolve_permission_rules(config_file)
    config_file.write_text(config_file.read_text(encoding="utf-8").replace(', "bad("', ''), encoding="utf-8")
    rules = resolve_permission_rules(config_file)
    assert rules.allow_matches("bash", {"command": "git status"})
    assert rules.deny_matches("bash", {"command": "rm x"})
    assert len(rules.deny) == 1
    matched = rules.allow_match("bash", {"command": "git status"})
    assert matched is not None and matched.source is PermissionRuleSource.USER


def test_legacy_run_command_permission_rule_fails_with_migration_help(tmp_path: Path) -> None:
    config_file = tmp_path / "agent.toml"
    config_file.write_text(
        '[permissions]\nallow = ["run_command(git *)"]\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="bash.*powershell"):
        resolve_permission_rules(config_file)


def test_resolve_permission_rules_absent_table(tmp_path: Path) -> None:
    rules = resolve_permission_rules(tmp_path / "absent.toml")
    assert rules.is_empty
