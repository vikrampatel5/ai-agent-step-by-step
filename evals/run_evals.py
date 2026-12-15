"""Step 6 - EVALUATE: check the whole run, not just the final answer.

For every case: did it pick the right tools? In the right order? Did it avoid
tools it must not use? How many steps did it take? Every trace is saved.
Re-run after every change (prompt, model, tools) and compare.

    uv run python evals/run_evals.py
"""
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import Agent, Guardrails, OpenAILLM, ToolBox, stdio  # noqa: E402


def is_subsequence(expected: list[str], actual: list[str]) -> bool:
    it = iter(actual)
    return all(any(a == e for a in it) for e in expected)


def check_run(trace, case: dict) -> dict:
    calls = trace.tool_calls
    checks = {
        "right_tools": set(case.get("expect_tools", [])) <= set(calls),
        "right_order": is_subsequence(case.get("expect_tools", []), calls),
        "no_forbidden": not (set(case.get("forbid_tools", [])) & set(calls)),
        "within_steps": trace.steps <= case.get("max_steps", 10),
    }
    checks["passed"] = all(checks.values())
    return checks


async def run_case(case: dict, llm, out_dir: Path) -> dict:
    approve = (lambda tool, args: True) if case.get("approve") else (lambda tool, args: False)
    async with ToolBox(stdio("servers/support_desk.py"), stdio("servers/knowledge.py")) as tools:
        result = await Agent(llm, tools, Guardrails(max_steps=10, approve=approve)).run(case["task"])
    path = result.trace.save(out_dir)
    return {"task": case["task"], "tools": result.trace.tool_calls, "steps": result.trace.steps,
            "trace": str(path), **check_run(result.trace, case)}


async def main() -> None:
    cases = [json.loads(l) for l in (ROOT / "evals/cases.jsonl").read_text().splitlines() if l.strip()]
    out_dir = ROOT / "evals/traces"
    llm = OpenAILLM()
    rows = [await run_case(c, llm, out_dir) for c in cases]
    for r in rows:
        mark = "✓" if r["passed"] else "✗"
        fails = [k for k in ("right_tools", "right_order", "no_forbidden", "within_steps") if not r[k]]
        print(f"{mark} {r['steps']:>2} steps  {r['task'][:60]:<60} {' '.join(fails)}")
    passed = sum(r["passed"] for r in rows)
    print(f"\n{passed} / {len(rows)} passed · model {llm.model}")
    with (ROOT / "evals/history.jsonl").open("a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "model": llm.model, "passed": passed, "total": len(rows)}) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
