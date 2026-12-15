"""Step 5 - GUARDRAILS.

1. A max step limit, so the agent never loops forever.
2. A human approval gate for risky tools (refunds, deleting data):
   the agent asks, you approve. A rejection is returned to the model as a
   tool error, so it can tell the user instead of retrying.
"""
import json
from dataclasses import dataclass, field
from typing import Callable

RISKY_TOOLS = {"issue_refund", "delete_customer_data"}


def ask_in_terminal(tool: str, args: dict) -> bool:
    answer = input(f"\n⚠  Agent wants to run {tool}({json.dumps(args)}). Approve? [y/N] ")
    return answer.strip().lower() in {"y", "yes"}


def deny_all(tool: str, args: dict) -> bool:
    return False


@dataclass
class Guardrails:
    max_steps: int = 10
    risky_tools: set[str] = field(default_factory=lambda: set(RISKY_TOOLS))
    approve: Callable[[str, dict], bool] = deny_all  # safe default: nothing risky runs unattended

    def needs_approval(self, tool: str) -> bool:
        return tool in self.risky_tools
