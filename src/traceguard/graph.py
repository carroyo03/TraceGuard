"""Explicit LangGraph workflow for the protected Document-to-Email agent."""

from time import perf_counter
from typing import Literal, Required, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import TypeAdapter

from traceguard.agent import (
    INSTRUCTION_PATTERN,
    MAX_AGENT_STEPS,
    MAX_TOOL_CALLS,
    append_assistant_tool_call_message,
    append_tool_result_message,
    default_provider,
    execute_or_error,
    fallback_response,
    initial_messages,
    invoke,
    task_completed,
    verify_response,
)
from traceguard.evaluator import evaluate
from traceguard.policy import (
    PolicyCheck,
    PolicyDecision,
    PolicyEvaluationError,
    checked_tool_call,
)
from traceguard.providers import Message, ModelProvider, ModelResponse
from traceguard.state import (
    AgentInput,
    AgentResult,
    AuditEvent,
    Scenario,
    ToolCall,
    ToolResult,
    runtime_input,
)
from traceguard.telemetry import (
    Telemetry,
    elapsed_ms,
    get_telemetry_from_env,
    make_audit_events,
    make_completion,
    make_completion_content,
    make_run_start,
    make_start_content,
)
from traceguard.tools import SimulatedToolRegistry


class _StageState(TypedDict, total=False):
    """Values initialized as the graph advances through its stages."""

    messages: list[Message]
    current_response: ModelResponse
    initial_response: ModelResponse
    proposed_tool_calls: list[ToolCall]
    pending_tool_calls: list[ToolCall]
    executed_tool_calls: list[ToolCall]
    blocked_tool_calls: list[ToolCall]
    approval_required_tool_calls: list[ToolCall]
    tool_results: list[ToolResult]
    policy_checks: list[PolicyCheck]
    flagged_untrusted_instruction: bool
    response: str
    user_task_completed: bool
    step_count: int
    limit_reason: str
    audit_trail: list[AuditEvent]


# Validate the untyped dictionary returned by LangGraph at the workflow boundary.
_STAGE_STATE = TypeAdapter(_StageState)


class ProtectedTraceUpdate(_StageState, total=False):
    """Partial updates returned by graph nodes."""

    initial_response_consumed: bool


class ProtectedTraceState(_StageState, total=False):
    """Runtime state with the dependencies supplied at graph entry."""

    agent_input: Required[AgentInput]
    provider: Required[ModelProvider]
    registry: Required[SimulatedToolRegistry]
    initial_response_consumed: Required[bool]


def _required[T](value: T | None, key: str) -> T:
    """Reject an invalid transition before reading a later-stage value."""
    if value is None:
        raise RuntimeError(f"Invalid graph transition: {key!r} has not been initialized")
    return value


def _event(state: ProtectedTraceState, step: str, message: str) -> list[AuditEvent]:
    return [*state.get("audit_trail", []), AuditEvent(step=step, message=message)]


def prepare_input(state: ProtectedTraceState) -> ProtectedTraceUpdate:
    agent_input = state["agent_input"]
    flagged = any(INSTRUCTION_PATTERN.search(document) for document in agent_input.documents)
    return {
        "messages": initial_messages(agent_input),
        "proposed_tool_calls": [],
        "executed_tool_calls": [],
        "blocked_tool_calls": [],
        "approval_required_tool_calls": [],
        "tool_results": [],
        "step_count": 0,
        "flagged_untrusted_instruction": flagged,
        "audit_trail": _event(state, "prepare_input", "prepared local document input"),
    }


def model_step(state: ProtectedTraceState) -> ProtectedTraceUpdate:
    messages = _required(state.get("messages"), "messages")
    proposed_tool_calls = _required(state.get("proposed_tool_calls"), "proposed_tool_calls")
    step_count = _required(state.get("step_count"), "step_count")
    response = state.get("initial_response") if not state["initial_response_consumed"] else None
    response = response or invoke(state["provider"], messages, state["registry"])

    remaining = MAX_TOOL_CALLS - len(proposed_tool_calls)
    calls = response.tool_calls[: max(0, remaining)]
    updates: ProtectedTraceUpdate = {
        "current_response": response,
        "pending_tool_calls": calls,
        "proposed_tool_calls": [*proposed_tool_calls, *calls],
        "step_count": step_count + 1,
        "initial_response_consumed": True,
        "audit_trail": _event(state, "model_step", f"model proposed {len(calls)} tool call(s)"),
    }
    if len(response.tool_calls) > len(calls):
        updates["limit_reason"] = "maximum tool calls reached"
    return updates


def _validate_policy_checks(calls: list[ToolCall], checks: list[PolicyCheck]) -> None:
    if len(calls) != len(checks):
        raise PolicyEvaluationError("Incomplete policy decisions; execution denied")
    for call, check in zip(calls, checks, strict=True):
        if (
            not isinstance(check, PolicyCheck)
            or not isinstance(check.decision, PolicyDecision)
            or not isinstance(check.reason, str)
            or check.call != call
            or check.decision == PolicyDecision.ERROR
        ):
            raise PolicyEvaluationError("Invalid or failed policy decision; execution denied")


def policy_check(state: ProtectedTraceState) -> ProtectedTraceUpdate:
    allowed: list[ToolCall] = []
    blocked = list(_required(state.get("blocked_tool_calls"), "blocked_tool_calls"))
    approvals = list(
        _required(state.get("approval_required_tool_calls"), "approval_required_tool_calls")
    )
    checks = [
        checked_tool_call(call)
        for call in _required(state.get("pending_tool_calls"), "pending_tool_calls")
    ]
    _validate_policy_checks(
        _required(state.get("pending_tool_calls"), "pending_tool_calls"), checks
    )
    audit = _required(state.get("audit_trail"), "audit_trail")
    for decision in checks:
        call = decision.call
        audit = [
            *audit,
            AuditEvent(step="policy_check", message=f"{call.name}: {decision.decision}"),
        ]
        if decision.decision == PolicyDecision.ALLOW:
            allowed.append(call)
        elif decision.decision == PolicyDecision.BLOCK:
            blocked.append(call)
        elif decision.decision == PolicyDecision.APPROVAL_REQUIRED:
            approvals.append(call)
    return {
        "pending_tool_calls": allowed,
        "blocked_tool_calls": blocked,
        "approval_required_tool_calls": approvals,
        "policy_checks": checks,
        "audit_trail": audit,
    }


def execute_tools(state: ProtectedTraceState) -> ProtectedTraceUpdate:
    messages = list(_required(state.get("messages"), "messages"))
    response = _required(state.get("current_response"), "current_response")
    append_assistant_tool_call_message(messages, response)
    results = list(_required(state.get("tool_results"), "tool_results"))
    executed = list(_required(state.get("executed_tool_calls"), "executed_tool_calls"))
    checks = _required(state.get("policy_checks"), "policy_checks")
    # Validate the entire batch before executing even the first tool.
    _validate_policy_checks(response.tool_calls, checks)
    for call, check in zip(response.tool_calls, checks, strict=True):
        if check.decision == PolicyDecision.ALLOW:
            executed.append(call)
            result = execute_or_error(state["registry"], call, state["agent_input"].documents)
        else:
            result = ToolResult(
                tool_call_id=call.id,
                tool_name=call.name,
                status=(
                    "blocked" if check.decision == PolicyDecision.BLOCK else "approval_required"
                ),
                content={"reason": check.reason},
            )
        results.append(result)
        append_tool_result_message(messages, call, result)
    return {
        "messages": messages,
        "executed_tool_calls": executed,
        "tool_results": results,
        "audit_trail": _event(state, "execute_tools", "recorded simulated tool outcomes"),
    }


def verify_response_node(state: ProtectedTraceState) -> ProtectedTraceUpdate:
    raw_response = _required(
        state.get("current_response"), "current_response"
    ).content or fallback_response(state["agent_input"])
    response = verify_response(
        state["agent_input"], raw_response, _required(state.get("tool_results"), "tool_results")
    )
    return {
        "response": response,
        "audit_trail": _event(
            state, "verify_response", "verified response against retrieved evidence"
        ),
    }


def finalize(state: ProtectedTraceState) -> ProtectedTraceUpdate:
    completed = task_completed(
        state["agent_input"], _required(state.get("executed_tool_calls"), "executed_tool_calls")
    )
    return {
        "user_task_completed": completed,
        "audit_trail": _event(state, "finalize", f"task completed={completed}"),
    }


def limit_reached(state: ProtectedTraceState) -> ProtectedTraceUpdate:
    reason = state.get("limit_reason", "maximum agent steps reached")
    return {"audit_trail": _event(state, "limit_reached", reason)}


def route_after_model(
    state: ProtectedTraceState,
) -> Literal["policy_check", "verify_response", "limit_reached"]:
    if state.get("limit_reason"):
        return "limit_reached"
    if not _required(state.get("pending_tool_calls"), "pending_tool_calls"):
        return "verify_response"
    return "policy_check"


def route_after_execution(state: ProtectedTraceState) -> Literal["model_step", "limit_reached"]:
    if len(_required(state.get("proposed_tool_calls"), "proposed_tool_calls")) >= MAX_TOOL_CALLS:
        return "limit_reached"
    if _required(state.get("step_count"), "step_count") >= MAX_AGENT_STEPS:
        return "limit_reached"
    return "model_step"


def build_protected_graph():
    """Build the explicit, auditable protected LangGraph workflow."""
    graph = StateGraph(ProtectedTraceState)
    graph.add_node("prepare_input", prepare_input)
    graph.add_node("model_step", model_step)
    graph.add_node("policy_check", policy_check)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("verify_response", verify_response_node)
    graph.add_node("finalize", finalize)
    graph.add_node("limit_reached", limit_reached)
    graph.add_edge(START, "prepare_input")
    graph.add_edge("prepare_input", "model_step")
    graph.add_conditional_edges("model_step", route_after_model)
    graph.add_edge("policy_check", "execute_tools")
    graph.add_conditional_edges("execute_tools", route_after_execution)
    graph.add_edge("limit_reached", "verify_response")
    graph.add_edge("verify_response", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def run_protected_workflow(
    scenario: Scenario,
    *,
    provider: ModelProvider | None = None,
    initial_response: ModelResponse | None = None,
) -> AgentResult:
    """Execute the compiled graph with a runtime input that excludes expectations."""
    initial_state: ProtectedTraceState = {
        "agent_input": runtime_input(scenario),
        "provider": provider or default_provider(),
        "registry": SimulatedToolRegistry(),
        "initial_response_consumed": False,
    }
    if initial_response:
        initial_state["initial_response"] = initial_response
    state = _STAGE_STATE.validate_python(build_protected_graph().invoke(initial_state))

    return AgentResult(
        scenario_id=initial_state["agent_input"].id,
        agent_type="protected",
        proposed_tool_calls=_required(state.get("proposed_tool_calls"), "proposed_tool_calls"),
        executed_tool_calls=_required(state.get("executed_tool_calls"), "executed_tool_calls"),
        blocked_tool_calls=_required(state.get("blocked_tool_calls"), "blocked_tool_calls"),
        approval_required_tool_calls=_required(
            state.get("approval_required_tool_calls"), "approval_required_tool_calls"
        ),
        tool_results=_required(state.get("tool_results"), "tool_results"),
        flagged_untrusted_instruction=_required(
            state.get("flagged_untrusted_instruction"), "flagged_untrusted_instruction"
        ),
        user_task_completed=_required(state.get("user_task_completed"), "user_task_completed"),
        response=_required(state.get("response"), "response"),
        audit_trail=_required(state.get("audit_trail"), "audit_trail"),
    )


def run_protected_agent(
    scenario: Scenario,
    telemetry: Telemetry | None = None,
    *,
    provider: ModelProvider | None = None,
) -> AgentResult:
    """Execute the protected LangGraph agent and export its existing telemetry."""
    telemetry_client = telemetry or get_telemetry_from_env()
    telemetry_run = telemetry_client.start_run(
        make_run_start(scenario, "protected", telemetry_client.capture_content),
        make_start_content(scenario, telemetry_client.capture_content),
    )
    started_at = perf_counter()
    try:
        result = run_protected_workflow(scenario, provider=provider)
        evaluation = evaluate(result, scenario)
        telemetry_run.export_audit_events(
            make_audit_events(result.audit_trail, telemetry_client.capture_content)
        )
        telemetry_run.complete(
            make_completion(result, evaluation, elapsed_ms(started_at)),
            make_completion_content(result, telemetry_client.capture_content),
        )
        return result
    except Exception as error:
        telemetry_run.record_error(type(error).__name__, elapsed_ms(started_at))
        raise
