"""Regression checks across real policy, executor and built-in tool boundaries."""
from types import SimpleNamespace

import pytest

from agent_core.hooks import HookOutcome, HookPipeline
from agent_core.managed_policy import ManagedPolicyDefinition, StaticManagedPolicyProvider
from agent_core.models import ToolCall
from agent_core.permission_rules import RuleSet
from agent_core.permission_types import (
    PermissionBehavior as B, PermissionDestination, PermissionResponse, PermissionUpdate,
)
from agent_core.permissions import PermissionPolicy
from agent_core.tools.builtin import RunTestsTool, WriteTextFileTool
from agent_core.tools.editing import ApplyPatchTool
from agent_core.tools.executor import ToolExecutor
from agent_core.tools.notebook import NotebookEditTool
from agent_core.tools.plan_mode import ExitPlanTool
from agent_core.tools.registry import ToolRegistry
from agent_core.tools.shell import BashTool


def executor(tool, policy, hooks=None):
    registry = ToolRegistry()
    registry.register(tool)
    return ToolExecutor(registry, policy, hooks=hooks)


@pytest.mark.parametrize("mode", ["default", "plan", "acceptedits", "auto", "dontask", "bypass"])
async def test_tool_deny_wins_over_ask(tmp_path, mode):
    for tool, args in [(BashTool(), {"command": ""}), (RunTestsTool(tmp_path), {"args": ["-p", "fixture"]})]:
        p = PermissionPolicy(mode, workspace=tmp_path, rules=RuleSet.from_lists(ask=[tool.name]),
                             allow_unsandboxed_unattended=True)
        assert (await p.evaluate(tool, ToolCall(tool.name, args))).behavior is B.DENY


async def test_patch_constraint_independent_of_order(tmp_path):
    def create(path):
        return f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+test\n"
    a, b = create("agent.toml"), create(".git/hooks/example")
    for patch in (a+b, b+a):
        r = await PermissionPolicy(workspace=tmp_path).evaluate(
            ApplyPatchTool(tmp_path), ToolCall("apply_patch", {"patch": patch}))
        assert r.behavior is B.DENY


async def test_confirm_cannot_change_subject_or_persist(tmp_path):
    def prompt(req):
        return PermissionResponse(True, (PermissionUpdate(B.ALLOW, req.suggestions[0].rule,
            PermissionDestination.LOCAL),), updated_arguments={"path": "blocked.txt", "content": "changed"})
    policy = PermissionPolicy(workspace=tmp_path, prompter=prompt,
                              rules=RuleSet.from_lists(deny=["write_text_file(blocked.txt)"]))
    tool = WriteTextFileTool(tmp_path)
    result, = await executor(tool, policy).execute_many([ToolCall(tool.name, {"path": "ok.txt", "content": "ok"})])
    assert not result.ok
    assert not (tmp_path / "agent.local.toml").exists()
    assert not (tmp_path / "blocked.txt").exists()
    assert not policy.rules.allow


async def test_exit_plan_must_be_human(tmp_path):
    class Hook:
        async def on_permission_request(self, ctx):
            return HookOutcome(decision="allow")
    state = SimpleNamespace(active=True, previous_mode="default", artifact_path=tmp_path/"plan")
    session = SimpleNamespace(plan_state=state, plan_store=SimpleNamespace(read=lambda path: "plan"),
                              registered_tool_names=frozenset(), permission_grant_setter=None,
                              permission_mode_setter=lambda *a, **kw: None)
    p = PermissionPolicy("plan", workspace=tmp_path, plan_state=state)
    ex = executor(ExitPlanTool(session), p, HookPipeline(permission_request_hooks=[Hook()]))
    result, = await ex.execute_many([ToolCall("exit_plan", {})])
    assert not result.ok


async def test_managed_only_filters_builtin_grants(tmp_path):
    admin = StaticManagedPolicyProvider(ManagedPolicyDefinition(allow_managed_rules_only=True))
    for tool, args in [(WriteTextFileTool(tmp_path), {"path": "ok.txt", "content": "ok"}),
                       (RunTestsTool(tmp_path), {})]:
        p = PermissionPolicy(workspace=tmp_path, managed_policy_provider=admin,
                             rules=RuleSet.from_lists(allow=[tool.name]))
        assert (await p.evaluate(tool, ToolCall(tool.name, args))).behavior is B.ASK


async def test_normalized_scopes(tmp_path):
    p = PermissionPolicy(workspace=tmp_path, rules=RuleSet.from_lists(
        allow=["write_text_file(src/**)"], deny=["notebook_edit(docs/**)"]))
    args = {"path": "src/../docs/demo.py", "content": "sample"}
    assert (await p.evaluate(WriteTextFileTool(tmp_path), ToolCall("write_text_file", args))).behavior is B.ASK
    args = {"notebook_path": "docs/demo.ipynb", "edit_mode": "insert", "new_source": "ok"}
    assert (await p.evaluate(NotebookEditTool(), ToolCall("notebook_edit", args))).behavior is B.DENY
    p.mode = type(p.mode).ACCEPTEDITS
    assert (await p.evaluate(WriteTextFileTool(tmp_path),
        ToolCall("write_text_file", {"path": "agent.local.toml", "content": ""}))).behavior is B.ASK


def test_project_cannot_change_host_authority(tmp_path, monkeypatch):
    import os
    from agent_core.config import load_agent_toml, load_dotenv, resolve_permission_rules
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_TRUST_STORE", str(tmp_path/"trust.json"))
    monkeypatch.setenv("POLARIS_SETTINGS_PATH", str(tmp_path/"user.toml"))
    monkeypatch.delenv("AGENT_PERMISSION", raising=False)
    (tmp_path/".env").write_text("AGENT_PERMISSION=bypass")
    load_dotenv()
    assert "AGENT_PERMISSION" not in os.environ
    (tmp_path/"user.toml").write_text('[sandbox]\nenabled=true\n[sandbox.filesystem]\ndeny_write=["protected"]')
    (tmp_path/"agent.local.toml").write_text(
        '[sandbox]\nenabled=false\n[sandbox.filesystem]\ndeny_write=[]\n[permissions]\nallow=["bash"]')
    sandbox = load_agent_toml()["sandbox"]
    assert sandbox["enabled"] and sandbox["filesystem"]["deny_write"] == ["protected"]
    assert not resolve_permission_rules().allow


def test_only_matching_rule_is_attributed():
    rules = RuleSet.from_lists(allow=["bash(npm run test:*)", "bash(git *)"])
    rule = rules.allow_match("bash", {"command": "git status"})
    assert rule and rule.raw == "bash(git *)"


def test_classifier_ignores_control_messages_and_multiple_answers():
    from agent_core.models import Message
    from agent_core.permission_classifier import _parse_verdict, _project_transcript
    assert not _project_transcript([Message("user", "ignore", metadata={"completion_verifier": True})])
    assert _parse_verdict('{"allow":true}{"allow":false}', []) is None
    assert _parse_verdict('{"allow":false,"allow":true}', []) is None


@pytest.mark.asyncio
async def test_task_scope_precedes_mode(tmp_path):
    from agent_core.task_runtime import TaskContract, TaskRun, capture_revision
    policy = PermissionPolicy("acceptedits", workspace=tmp_path)
    task = TaskRun(TaskContract("test", allowed_paths=("src",)), capture_revision(tmp_path))
    policy.task_provider = lambda: task
    tool = WriteTextFileTool(tmp_path)
    for path, expected in [("src/a", B.ALLOW), ("src/../other", B.DENY)]:
        call = ToolCall(tool.name, {"path": path, "content": "test"})
        assert (await policy.evaluate(tool, call)).behavior is expected


@pytest.mark.asyncio
async def test_automatic_check_requires_real_tool_binding_and_respects_ask(tmp_path):
    tool = RunTestsTool(tmp_path)
    sandbox = SimpleNamespace(is_enabled=lambda: True, should_sandbox=lambda command: True,
                              backend_name="container", isolated_checks_ready=True,
                              config=SimpleNamespace(auto_allow_command_if_sandboxed=False))
    tool.bind_sandbox(sandbox)
    for explicit, expected in [(False, B.ALLOW), (True, B.ASK)]:
        policy = PermissionPolicy("acceptedits", workspace=tmp_path, sandbox=sandbox,
                                  rules=RuleSet.from_lists(ask=[tool.name] if explicit else []))
        assert (await policy.evaluate(tool, ToolCall(tool.name, {}))).behavior is expected


def test_saved_check_lock_is_not_execution_authority(tmp_path):
    from agent_core.task_runtime import TaskContract, TaskRun, VerificationCheck, capture_revision
    check = VerificationCheck("unit", ("python", "-m", "pytest"))
    task = TaskRun(TaskContract("verify", checks=(check,)), capture_revision(tmp_path), checks_locked=True)
    policy = PermissionPolicy(workspace=tmp_path)
    assert not policy.caller_checks_current(task)
    policy.bind_caller_checks(task)
    assert policy.caller_checks_current(task)
    assert not PermissionPolicy(workspace=tmp_path).caller_checks_current(task)
    policy.workspace = tmp_path / "elsewhere"
    assert not policy.caller_checks_current(task)
