"""Unit & integration tests for Corbel v16.0 engine hardening."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from core.engine import (
    EngineConfig,
    SubAgentSpec,
    _build_interrupt_map,
    _get_known_registry_tools,
    _index_permitted_tools,
    _make_filesystem_permissions,
    _resolve_subagents,
    _validate_workspace,
    build_agent,
    validate_engine_config,
)


@dataclass
class _DummyTool:
    name: str


@dataclass
class _DummyPrincipal:
    user_id: str = "alice"
    tenant_id: str = "tenant-a"
    scopes: frozenset[str] = frozenset({"chat:run"})


class _DummyRegistry:
    def __init__(self, all_tools: list[str], permitted: list[str], approval: Any):
        self._tools = {(None, name): _DummyTool(name) for name in all_tools}
        self._permitted = [_DummyTool(name) for name in permitted]
        self._approval = approval

    def tools_for(self, principal: Any) -> list[_DummyTool]:
        return list(self._permitted)

    def approval_required_for(self, tenant_id: str) -> Any:
        return self._approval


class _NotARegistry:
    pass


def test_collection_approval_classifies_every_permitted_tool() -> None:
    registry = _DummyRegistry(
        all_tools=["tool_a", "tool_b"],
        permitted=["tool_a", "tool_b"],
        approval=frozenset({"tool_a"}),
    )
    imap = _build_interrupt_map(registry, _DummyPrincipal(), ["tool_a", "tool_b"])
    assert imap == {"tool_a": True, "tool_b": False}


@pytest.mark.parametrize("bad_return", ["tool_a", b"tool_a", 123, None, object()])
def test_interrupt_map_rejects_unsupported_return_types(bad_return: Any) -> None:
    registry = _DummyRegistry(all_tools=["tool_a"], permitted=["tool_a"], approval=bad_return)
    with pytest.raises(TypeError, match=r"approval_required_for\(\) must return"):
        _build_interrupt_map(registry, _DummyPrincipal(), ["tool_a"])


def test_invalid_registry_rejected_by_runtime_protocol(tmp_path: Path) -> None:
    cfg = EngineConfig(workspace_dir=tmp_path)
    with pytest.raises(TypeError, match="ToolRegistryProtocol"):
        validate_engine_config(cfg, _NotARegistry())  # type: ignore[arg-type]


def test_workspace_validation_blocks_hard_links(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "docs").mkdir(parents=True)
    (ws / "work").mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    try:
        os.link(outside, ws / "docs" / "hardlink.txt")
    except (OSError, NotImplementedError):
        pytest.skip("Hard link creation not supported in this environment")

    with pytest.raises(RuntimeError, match="hard-linked file blocked"):
        _validate_workspace(ws, require_subdirs=True)


def test_startup_validation_checks_workspace_and_multiple_principals(tmp_path: Path) -> None:
    registry = _DummyRegistry(all_tools=["t1"], permitted=["t1"], approval={"t1": False})
    cfg = EngineConfig(
        workspace_dir=tmp_path,
        strict_approval_classification=True,
        require_workspace_subdirs=True,
    )

    with pytest.raises(RuntimeError, match="missing required directory '/docs'"):
        validate_engine_config(
            cfg,
            registry,
            startup_principals=[_DummyPrincipal(tenant_id="t-a"), _DummyPrincipal(tenant_id="t-b")],
            startup_workspace_dir=tmp_path,
        )

    (tmp_path / "docs").mkdir()
    (tmp_path / "work").mkdir()
    plan = validate_engine_config(
        cfg,
        registry,
        startup_principals=[_DummyPrincipal(tenant_id="t-a"), _DummyPrincipal(tenant_id="t-b")],
        startup_workspace_dir=tmp_path,
    )
    assert plan.known_tools == {"t1"}


def test_blank_tool_names_in_subagent_spec_rejected(tmp_path: Path) -> None:
    registry = _DummyRegistry(all_tools=["t1"], permitted=["t1"], approval=frozenset())

    bad_allowed = EngineConfig(
        workspace_dir=tmp_path,
        subagents=(
            SubAgentSpec(
                name="rev",
                description="A",
                system_prompt="p",
                allowed_tools=("t1", "   "),
            ),
        ),
    )
    with pytest.raises(ValueError, match="allowed_tools contains blank or invalid tool name"):
        validate_engine_config(bad_allowed, registry)


def test_build_agent_wires_typed_checkpointer_and_middleware_caps(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "work").mkdir()
    registry = _DummyRegistry(all_tools=["t1"], permitted=["t1"], approval=frozenset({"t1"}))
    cfg = EngineConfig(
        workspace_dir=tmp_path,
        max_model_calls=7,
        max_tool_calls=5,
        max_thread_tool_calls=12,
        require_workspace_subdirs=True,
        subagents=(
            SubAgentSpec(
                name="writer",
                description="Drafts in /work",
                system_prompt="p",
                allowed_tools=("t1",),
                required_tools=("t1",),
                run_limit=3,
                tool_call_limit=4,
                thread_tool_call_limit=9,
                read_only=False,
            ),
        ),
    )
    saver = InMemorySaver()

    with patch("core.engine.create_deep_agent", return_value="AGENT_OBJ") as mock_create:
        result = build_agent(
            model="fake-model",
            registry=registry,
            principal=_DummyPrincipal(),
            config=cfg,
            checkpointer=saver,
        )

    assert result == "AGENT_OBJ"
    kwargs = mock_create.call_args.kwargs
    assert kwargs["checkpointer"] is saver
    assert kwargs["interrupt_on"] == {"t1": True}
    assert isinstance(kwargs["middleware"][0], ModelCallLimitMiddleware)
    assert isinstance(kwargs["middleware"][1], ToolCallLimitMiddleware)
