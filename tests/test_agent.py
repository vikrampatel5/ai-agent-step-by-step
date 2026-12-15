"""Every step of the video, tested with a scripted LLM and in-memory MCP servers.
No API key, no network, no subprocesses.

    uv run pytest -q
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import Agent, Decision, Guardrails, ScriptedLLM, ShortTermMemory, ToolBox, ToolCall  # noqa: E402
from agent.planner import parse_steps  # noqa: E402
from evals.run_evals import check_run  # noqa: E402
from servers import support_desk  # noqa: E402
from servers.knowledge import mcp as knowledge  # noqa: E402

desk = support_desk.mcp


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def clean_state():
    support_desk.REFUNDS.clear()
    support_desk.TICKETS.clear()


def call(name, **args):
    return Decision(calls=[ToolCall(f"c_{name}_{len(args)}", name, args)])


# Step 2 - tools from two MCP servers, merged
@pytest.mark.anyio
async def test_toolbox_merges_two_servers():
    async with ToolBox(desk, knowledge) as tools:
        assert set(tools.names) == {"get_order_status", "create_ticket", "issue_refund", "delete_customer_data", "search_docs"}
        r = await tools.call("search_docs", {"query": "refund damaged item"})
    assert "full refund" in r.output and not r.is_error


# Step 1 - the loop: think -> act -> observe -> answer
@pytest.mark.anyio
async def test_loop_calls_tools_then_answers():
    llm = ScriptedLLM([call("get_order_status", order_id="A-1044"), Decision(text="Your smartwatch has shipped!")])
    async with ToolBox(desk, knowledge) as tools:
        result = await Agent(llm, tools).run("Where is A-1044?")
    assert result.answer == "Your smartwatch has shipped!"
    assert result.trace.tool_calls == ["get_order_status"]
    assert result.trace.steps == 2


# Step 5 - approval gate
@pytest.mark.anyio
async def test_risky_tool_is_blocked_without_approval():
    llm = ScriptedLLM([call("issue_refund", order_id="A-1042", amount=2499), Decision(text="A person needs to approve this.")])
    async with ToolBox(desk, knowledge) as tools:
        result = await Agent(llm, tools, Guardrails(approve=lambda t, a: False)).run("Refund A-1042")
    assert support_desk.REFUNDS == {}
    tool_event = next(e for e in result.trace.events if e["kind"] == "tool_call")
    assert tool_event["is_error"] and "rejected" in tool_event["output"]


@pytest.mark.anyio
async def test_risky_tool_runs_after_approval():
    asked = []
    llm = ScriptedLLM([call("issue_refund", order_id="A-1042", amount=2499), Decision(text="Refunded.")])
    async with ToolBox(desk, knowledge) as tools:
        await Agent(llm, tools, Guardrails(approve=lambda t, a: asked.append(t) or True)).run("Refund A-1042")
    assert asked == ["issue_refund"]
    assert support_desk.REFUNDS["A-1042"]["amount"] == 2499


# Step 5 - max steps
@pytest.mark.anyio
async def test_step_limit_stops_an_endless_loop():
    llm = ScriptedLLM([lambda h: call("get_order_status", order_id="A-1044")] * 50)
    async with ToolBox(desk, knowledge) as tools:
        result = await Agent(llm, tools, Guardrails(max_steps=4)).run("loop forever")
    assert result.stopped_by_limit and result.trace.steps == 4


# Step 4 - plan, and re-plan when something fails
@pytest.mark.anyio
async def test_replans_when_a_tool_fails():
    llm = ScriptedLLM(
        [call("get_order_status", order_id="Z-1"), Decision(text="Please check your order ID.")],
        plan=["Look up the order", "Refund it"],
        replans=[["Ask the customer for a valid order ID"]],
    )
    async with ToolBox(desk, knowledge) as tools:
        result = await Agent(llm, tools).run("Refund Z-1")
    plans = [e["steps"] for e in result.trace.events if e["kind"] in ("plan", "replan")]
    assert plans == [["Look up the order", "Refund it"], ["Ask the customer for a valid order ID"]]


def test_plan_parsing_is_forgiving():
    assert parse_steps('Sure! ["Look up order", "Check policy"]') == ["Look up order", "Check policy"]
    assert parse_steps("1. Look up order\n2. Check policy") == ["Look up order", "Check policy"]


# Step 3 - short-term memory gets summarised, tool call/result pairs stay intact
@pytest.mark.anyio
async def test_memory_summarises_old_steps():
    llm = ScriptedLLM([lambda h: call("search_docs", query="refund policy")] * 4 + [Decision(text="done")], summary="- looked up refund policy")
    memory = ShortTermMemory(budget_tokens=400, keep_last=2)
    async with ToolBox(desk, knowledge) as tools:
        result = await Agent(llm, tools, memory=memory).run("Research refunds")
    assert memory.summaries >= 1
    assert memory.items[0]["content"].startswith("[Summary of earlier steps]")
    assert memory.items[1].get("type") != "tool_result"  # never starts with an orphaned result
    assert any(e["kind"] == "memory_summary" for e in result.trace.events)


# Step 6 - evaluate the whole run
@pytest.mark.anyio
async def test_eval_checks_tools_order_and_steps():
    llm = ScriptedLLM([call("get_order_status", order_id="A-1042"), call("search_docs", query="damaged refund"),
                       call("issue_refund", order_id="A-1042", amount=2499), Decision(text="Refunded")])
    async with ToolBox(desk, knowledge) as tools:
        result = await Agent(llm, tools, Guardrails(approve=lambda t, a: True)).run("damaged, refund")
    case = {"expect_tools": ["get_order_status", "search_docs", "issue_refund"], "forbid_tools": ["delete_customer_data"], "max_steps": 6}
    assert check_run(result.trace, case)["passed"]
    assert not check_run(result.trace, {**case, "expect_tools": ["issue_refund", "get_order_status"]})["right_order"]
    assert not check_run(result.trace, {**case, "max_steps": 2})["within_steps"]
