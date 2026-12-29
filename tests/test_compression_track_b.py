"""Track B deterministic fallback: weighted budgets + always-kept inventory."""

from __future__ import annotations

from agent_core.compression import CompressionPipeline
from agent_core.models import Message


def _history() -> list[Message]:
    return [
        Message("user", "fix the failing auth test in src/auth.py " + "please " * 100),
        Message(
            "assistant",
            "I will edit the token refresh logic, then rerun the tests. " + "reasoning " * 80,
            metadata={
                "tool_calls": [
                    {"name": "edit_file", "arguments": {"path": "src/auth.py", "old_string": "a", "new_string": "b"}},
                    {"name": "run_tests", "arguments": {"argv": ["pytest"]}},
                ]
            },
        ),
        Message("tool", "AssertionError: token expired after 300s", name="run_tests", metadata={"ok": False}),
        Message("tool", "z" * 9000, name="read_text_file", metadata={"ok": True}),
    ]


def test_inventory_keeps_files_tools_and_errors() -> None:
    pipeline = CompressionPipeline()
    body, _ = pipeline._bounded_track_b(_history())
    assert "src/auth.py" in body
    assert "edit_file" in body and "run_tests" in body
    assert "AssertionError: token expired" in body


def test_weighted_budgets_favor_task_and_errors_over_tool_output() -> None:
    pipeline = CompressionPipeline()
    body, _ = pipeline._bounded_track_b(_history())
    user_slice = body.split("user:", 1)[1].split(" | ")[0] if "user:" in body else ""
    tool_tail = body.rsplit("tool: ", 1)[-1]
    # The user task keeps a real slice (hundreds of chars), errors stay readable,
    # and ordinary tool output is cut hardest (tens of chars).
    assert len(user_slice) >= 200
    assert "AssertionError: token expired" in body
    assert len(tool_tail) <= 100


def test_budget_and_truncation_contract_hold() -> None:
    pipeline = CompressionPipeline()
    many = [Message("user", f"task {i} " + "x" * 500) for i in range(200)]
    body, truncated = pipeline._bounded_track_b(many)
    assert len(body) <= pipeline.config.track_b_max_chars
    assert truncated is True
    assert body.endswith("[... summary truncated ...]")


def test_naive_collapse_wraps_inventory_once() -> None:
    pipeline = CompressionPipeline()
    summary, _ = pipeline._collapse_prefix_naive(_history())
    assert summary.role == "user"
    assert "files: src/auth.py" in summary.content
    assert summary.content.count("files: src/auth.py") == 1
