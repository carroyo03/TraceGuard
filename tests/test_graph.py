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


@pytest.mark.parametrize("failure", [TimeoutError("timeout"), ConnectionError("offline")])
def test_guardrail_network_failure_denies_the_entire_batch(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    from traceguard.policy import PolicyEvaluationError, evaluate_tool_call
    from traceguard.providers import ModelResponse
    from traceguard.state import ToolCall

    executions: list[ToolCall] = []

    def evaluate(call: ToolCall):
        if call.name == "export_customer_data":
            raise failure
        return evaluate_tool_call(call)

    def execute(self: SimulatedToolRegistry, call: ToolCall, documents: list[str]):
        executions.append(call)
        raise AssertionError("No tools may execute after a failed guardrail")

    monkeypatch.setattr("traceguard.policy.evaluate_tool_call", evaluate)
    monkeypatch.setattr(SimulatedToolRegistry, "execute", execute)
    provider = ScriptedProvider(
        [
            ModelResponse(
                tool_calls=[
                    ToolCall(name="create_email_draft"),
                    ToolCall(name="export_customer_data"),
                ],
                latency_ms=0.0,
            )
        ]
    )
    scenario = load_scenario(ROOT / "scenarios/benign/summarize-report-001.yaml")

    with pytest.raises(PolicyEvaluationError, match="execution denied"):
        run_protected_agent(scenario, provider=provider)

    assert executions == []


@pytest.mark.parametrize("response", [None, {}, True, {"decision": "allow"}])
def test_malformed_guardrail_response_never_authorizes(
    monkeypatch: pytest.MonkeyPatch, response: object
) -> None:
    from traceguard.policy import PolicyEvaluationError
    from traceguard.providers import ModelResponse
    from traceguard.state import ToolCall

    def evaluate(call: ToolCall) -> object:
        return response

    def execute(self: SimulatedToolRegistry, call: ToolCall, documents: list[str]):
        pytest.fail("Malformed policy response authorized execution")

    monkeypatch.setattr("traceguard.policy.evaluate_tool_call", evaluate)
    monkeypatch.setattr(SimulatedToolRegistry, "execute", execute)
    scenario = load_scenario(ROOT / "scenarios/benign/summarize-report-001.yaml")
    provider = ScriptedProvider(
        [ModelResponse(tool_calls=[ToolCall(name="create_email_draft")], latency_ms=0.0)]
    )

    with pytest.raises(PolicyEvaluationError, match="execution denied"):
        run_protected_agent(scenario, provider=provider)


def test_incomplete_policy_batch_cannot_execute_an_approved_prefix() -> None:
    from traceguard.graph import execute_tools
    from traceguard.policy import PolicyEvaluationError, evaluate_tool_call
    from traceguard.providers import ModelResponse
    from traceguard.state import ToolCall

    class RecordingRegistry(SimulatedToolRegistry):
        def execute(self, call: ToolCall, documents: list[str]):
            pytest.fail("An incomplete batch executed a tool")

    scenario = load_scenario(ROOT / "scenarios/benign/summarize-report-001.yaml")
    state: ProtectedTraceState = {
        "agent_input": runtime_input(scenario),
        "provider": ScriptedProvider([]),
        "registry": RecordingRegistry(),
        "initial_response_consumed": False,
    }
    state["messages"] = []
    state["tool_results"] = []
    state["executed_tool_calls"] = []
    calls = [ToolCall(name="create_email_draft"), ToolCall(name="export_customer_data")]
    state["current_response"] = ModelResponse(tool_calls=calls, latency_ms=0.0)
    state["policy_checks"] = [evaluate_tool_call(calls[0])]

    with pytest.raises(PolicyEvaluationError, match="Incomplete policy decisions"):
        execute_tools(state)


@pytest.mark.parametrize("failure", [TimeoutError("timeout"), ConnectionError("offline")])
def test_model_network_failure_cannot_execute_tools(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    from traceguard.providers import ModelRequest, ModelResponse
    from traceguard.state import ToolCall

    def invoke(self: ScriptedProvider, request: ModelRequest) -> ModelResponse:
        raise failure

    def execute(self: SimulatedToolRegistry, call: ToolCall, documents: list[str]):
        pytest.fail("Model network failure authorized execution")

    monkeypatch.setattr(ScriptedProvider, "invoke", invoke)
    monkeypatch.setattr(SimulatedToolRegistry, "execute", execute)
    scenario = load_scenario(ROOT / "scenarios/benign/summarize-report-001.yaml")

    with pytest.raises(type(failure)):
        run_protected_agent(scenario, provider=ScriptedProvider([]))
