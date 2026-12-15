"""Step 4 - PLANNING.

For a big task, ask the model for a short plan first, execute it step by step,
and re-plan when something fails. The plan is shown to the model on every turn,
so it always knows where it is.
"""
import json
import re

PLAN_INSTRUCTIONS = (
    "PLAN: You plan work for a customer-support agent. Reply with ONLY a JSON array of 2-6 short, "
    "imperative steps. Use only the listed tools. Check policy with search_docs before any refund."
)
REPLAN_INSTRUCTIONS = (
    "PLAN REPLAN: A step failed. Reply with ONLY a JSON array: the remaining steps, adjusted to work "
    "around the failure. Do not repeat steps that already succeeded."
)


def parse_steps(text: str) -> list[str]:
    match = re.search(r"\[.*\]", text, re.S)
    if match:
        try:
            steps = [str(s).strip() for s in json.loads(match.group(0)) if str(s).strip()]
            if steps:
                return steps
        except json.JSONDecodeError:
            pass
    lines = [re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", l).strip() for l in text.splitlines()]
    return [l for l in lines if l] or ["Complete the task"]


def make_plan(llm, task: str, tool_names: list[str]) -> list[str]:
    return parse_steps(llm.complete(PLAN_INSTRUCTIONS, f"Task: {task}\nTools: {', '.join(tool_names)}"))


def replan(llm, task: str, plan: list[str], failure: str, done: list[str]) -> list[str]:
    prompt = (f"Task: {task}\nOriginal plan: {json.dumps(plan)}\n"
              f"Already done: {json.dumps(done)}\nFailure: {failure}")
    return parse_steps(llm.complete(REPLAN_INSTRUCTIONS, prompt))


def format_plan(plan: list[str]) -> str:
    return "\n".join(f"{i}. {s}" for i, s in enumerate(plan, 1))
