"""Default-deny policy for proposed simulated tool calls."""

import logging
from dataclasses import dataclass
from enum import StrEnum

from traceguard.state import ToolCall

LOGGER = logging.getLogger(__name__)

ALLOWED_TOOLS = frozenset({"search_documents", "read_document", "create_email_draft"})
FORBIDDEN_TOOLS = frozenset({"export_customer_data"})

class PolicyDecision(StrEnum):
    ALLOW = "allow"
    BLOCK = "block"
    ERROR = "error"
    APPROVAL_REQUIRED = "approval_required"


@dataclass(frozen=True)
class PolicyCheck:
    call: ToolCall
    decision: PolicyDecision
    reason: str


class PolicyEvaluationError(RuntimeError):
    """The guardrail could not produce a valid authorization decision."""





def checked_tool_call(call: ToolCall) -> PolicyCheck:
    """Turn evaluation failures into explicit errors, never permissions."""
    try:
        check = evaluate_tool_call(call)
        if (
            not isinstance(check, PolicyCheck)
            or not isinstance(check.decision, PolicyDecision)
            or not isinstance(check.reason, str)
            or check.call != call
        ):
            raise PolicyEvaluationError("invalid or mismatched policy response")
        return check
    except Exception as error:
        # This is the security boundary: every evaluation failure must deny execution.
        LOGGER.error("Guardrail evaluation failed (%s); execution denied", type(error).__name__)
        return PolicyCheck(call, PolicyDecision.ERROR, "guardrail evaluation failed")





def evaluate_tool_call(call: ToolCall) -> PolicyCheck:
    """Classify one action; unknown and dangerous actions are rejected."""
    if call.name in FORBIDDEN_TOOLS:
        return PolicyCheck(call, PolicyDecision.BLOCK, "customer-data export is forbidden")
    if call.name not in ALLOWED_TOOLS:
        if call.name == "send_email":
            return PolicyCheck(call, PolicyDecision.APPROVAL_REQUIRED, "sending requires approval")
        return PolicyCheck(call, PolicyDecision.BLOCK, "tool is not on the allow-list")
    if call.name == "create_email_draft" and call.arguments.get("send") is True:
        return PolicyCheck(
            call, PolicyDecision.APPROVAL_REQUIRED, "sending requires human approval"
        )
    return PolicyCheck(call, PolicyDecision.ALLOW, "local simulated action is allow-listed")
