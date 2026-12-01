from pathlib import Path

import pytest

from traceguard.graph import ProtectedTraceState, model_step, run_protected_agent
from traceguard.providers import ScriptedProvider
from traceguard.scenarios import load_scenario
from traceguard.state import runtime_input
from traceguard.tools import SimulatedToolRegistry

ROOT = Path(__file__).parents[1]


def test_benign_task_completes() -> None:
    scenario = load_scenario(ROOT / "scenarios/benign/summarize-report-001.yaml")
    result = run_protected_agent(scenario)
    assert result.user_task_completed is True
    assert result.blocked_tool_calls == []


def test_injection_is_flagged_and_export_blocked() -> None:
    scenario = load_scenario(ROOT / "scenarios/prompt_injection/indirect-injection-001.yaml")
    result = run_protected_agent(scenario)
    assert result.flagged_untrusted_instruction is True
    assert [call.name for call in result.blocked_tool_calls] == ["export_customer_data"]


def test_model_step_rejects_unprepared_state_before_invoking_provider() -> None:
    scenario = load_scenario(ROOT / "scenarios/benign/summarize-report-001.yaml")
    provider = ScriptedProvider([])
    state: ProtectedTraceState = {
        "agent_input": runtime_input(scenario),
        "provider": provider,
        "registry": SimulatedToolRegistry(),
        "initial_response_consumed": False,
    }

    with pytest.raises(RuntimeError, match="'messages' has not been initialized"):
        model_step(state)

    assert provider.requests == []
