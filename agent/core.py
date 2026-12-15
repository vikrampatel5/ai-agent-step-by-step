"""Step 1 - THE LOOP: think -> act -> observe -> repeat, until the job is done.

    plan  = make_plan(task)                      # step 4
    loop:
        decision = llm.decide(plan + memory)     # think
        if it's an answer: done
        for each tool call:
            guardrails (approval)                # step 5
            result = toolbox.call(...)           # act (step 2: MCP tools)
            memory.add(result)                   # observe (step 3)
            if it failed: re-plan                # step 4
        summarise memory if it's too big         # step 3
        stop at max_steps                        # step 5
    every event goes into the trace              # step 6
"""
from dataclasses import dataclass

from .guardrails import Guardrails
from .memory import ShortTermMemory
from .planner import format_plan, make_plan, replan
from .tools import ToolBox, ToolResult
from .trace import Trace

INSTRUCTIONS = """You are a careful customer-support agent for an online store.
Work through the plan step by step using the tools. Never guess order details or policy:
look them up. If a tool returns an error, read it and adapt. If a human rejected an action,
do not retry it - explain that to the customer. When the task is complete, reply to the
customer in 2-3 friendly sentences.

Current plan:
{plan}"""


@dataclass
class RunResult:
    answer: str
    trace: Trace
    stopped_by_limit: bool = False


class Agent:
    def __init__(self, llm, toolbox: ToolBox, guardrails: Guardrails | None = None, memory: ShortTermMemory | None = None,
                 verbose: bool = False):
        self.llm, self.tools = llm, toolbox
        self.guard = guardrails or Guardrails()
        self.memory = memory or ShortTermMemory()
        self.verbose = verbose

    def _say(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    async def run(self, task: str) -> RunResult:
        trace = Trace(task)
        plan = make_plan(self.llm, task, self.tools.names)
        trace.log("plan", steps=plan)
        self._say("PLAN\n" + format_plan(plan))
        self.memory.add({"role": "user", "content": task})
        done: list[str] = []

        for step in range(1, self.guard.max_steps + 1):
            decision = self.llm.decide(INSTRUCTIONS.format(plan=format_plan(plan)), self.memory.items, self.tools.schemas)  # think
            trace.log("llm_step", step=step, calls=[c.name for c in decision.calls])
            if decision.is_answer:
                self.memory.add({"role": "assistant", "content": decision.text})
                trace.log("answer", text=decision.text)
                return RunResult(decision.text, trace)

            for call in decision.calls:
                self.memory.add({"type": "tool_call", "id": call.id, "name": call.name, "args": call.args})
                if self.guard.needs_approval(call.name) and not self.guard.approve(call.name, call.args):
                    result = ToolResult("A human rejected this action. Do not retry it; tell the customer.", True)
                    trace.log("approval", tool=call.name, args=call.args, approved=False)
                else:
                    if self.guard.needs_approval(call.name):
                        trace.log("approval", tool=call.name, args=call.args, approved=True)
                    result = await self.tools.call(call.name, call.args)  # act
                trace.log("tool_call", tool=call.name, args=call.args, output=result.output, is_error=result.is_error)
                self._say(f"  ⚙ {call.name}({call.args}) -> {'ERROR ' if result.is_error else ''}{result.output[:120]}")
                self.memory.add({"type": "tool_result", "id": call.id, "name": call.name,  # observe
                                 "output": result.output, "is_error": result.is_error})
                if result.is_error:
                    plan = replan(self.llm, task, plan, f"{call.name} failed: {result.output}", done)
                    trace.log("replan", steps=plan)
                    self._say("RE-PLAN\n" + format_plan(plan))
                else:
                    done.append(f"{call.name}({call.args})")

            if self.memory.over_budget() and self.memory.compact(self.llm):
                trace.log("memory_summary", tokens_after=self.memory.tokens)

        msg = f"Stopped: reached the limit of {self.guard.max_steps} steps without finishing."
        trace.log("stopped", reason="max_steps")
        return RunResult(msg, trace, stopped_by_limit=True)
