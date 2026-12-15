"""The LLM, behind a tiny interface so the agent never depends on one provider.

    decide(instructions, history, tools) -> Decision   # think: answer, or call tools
    complete(instructions, prompt)       -> str        # plain text (plans, summaries)

History items are provider-neutral dicts:
    {"role": "user" | "assistant", "content": str}
    {"type": "tool_call",   "id": str, "name": str, "args": dict}
    {"type": "tool_result", "id": str, "name": str, "output": str, "is_error": bool}
"""
import json
import os
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Decision:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)

    @property
    def is_answer(self) -> bool:
        return not self.calls


class OpenAILLM:
    def __init__(self, model: str | None = None):
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model or os.getenv("LLM_MODEL", "gpt-5.6-terra")

    @staticmethod
    def _to_input(history: list[dict]) -> list[dict]:
        out = []
        for h in history:
            if h.get("type") == "tool_call":
                out.append({"type": "function_call", "call_id": h["id"], "name": h["name"], "arguments": json.dumps(h["args"])})
            elif h.get("type") == "tool_result":
                prefix = "ERROR: " if h.get("is_error") else ""
                out.append({"type": "function_call_output", "call_id": h["id"], "output": prefix + h["output"]})
            else:
                out.append({"role": h["role"], "content": h["content"]})
        return out

    def decide(self, instructions: str, history: list[dict], tools: list[dict]) -> Decision:
        resp = self.client.responses.create(
            model=self.model,
            instructions=instructions,
            input=self._to_input(history),
            tools=[{"type": "function", **t} for t in tools],
        )
        calls = [
            ToolCall(o.call_id, o.name, json.loads(o.arguments or "{}")) for o in resp.output if o.type == "function_call"
        ]
        return Decision(text=resp.output_text or "", calls=calls)

    def complete(self, instructions: str, prompt: str) -> str:
        return self.client.responses.create(model=self.model, instructions=instructions, input=prompt).output_text


class ScriptedLLM:
    """A fake LLM for tests and offline demos: plays back a fixed script."""

    def __init__(self, decisions: list, plan: list[str] | None = None, replans: list[list[str]] | None = None, summary: str = "summary"):
        self.decisions = list(decisions)
        self.plan = plan or ["Do the task"]
        self.replans = list(replans or [])
        self.summary = summary
        self.seen_tools: list[list[str]] = []

    def decide(self, instructions, history, tools) -> Decision:
        self.seen_tools.append([t["name"] for t in tools])
        nxt = self.decisions.pop(0) if self.decisions else Decision(text="(script finished)")
        return nxt(history) if callable(nxt) else nxt

    def complete(self, instructions, prompt) -> str:
        if "PLAN" in instructions:
            steps = self.replans.pop(0) if ("REPLAN" in instructions and self.replans) else self.plan
            return json.dumps(steps)
        return self.summary
