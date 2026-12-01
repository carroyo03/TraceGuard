"""TraceGuard: deterministic security regression tests for document agents."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from traceguard.graph import run_protected_agent as run_protected_agent

__all__ = ["run_protected_agent"]


def __getattr__(name: str) -> object:
    """Load the LangGraph workflow only for the package-level convenience export."""
    if name == "run_protected_agent":
        from traceguard.graph import run_protected_agent

        return run_protected_agent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
