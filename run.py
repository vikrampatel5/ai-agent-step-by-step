"""Run the agent on a task, with both MCP servers and a human approval prompt.

    export OPENAI_API_KEY=sk-...
    uv run python run.py "Order A-1042 arrived damaged. Please refund me."
"""
import argparse
import asyncio

from agent import Agent, Guardrails, OpenAILLM, ToolBox, ask_in_terminal, stdio


async def main(task: str, max_steps: int) -> None:
    async with ToolBox(stdio("servers/support_desk.py"), stdio("servers/knowledge.py")) as tools:
        print(f"tools: {', '.join(tools.names)}\n")
        agent = Agent(OpenAILLM(), tools, Guardrails(max_steps=max_steps, approve=ask_in_terminal), verbose=True)
        result = await agent.run(task)
        print("\nANSWER\n" + result.answer)
        print(f"\ntrace saved: {result.trace.save()}  ({result.trace.steps} steps, tools: {result.trace.tool_calls})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("--max-steps", type=int, default=10)
    a = p.parse_args()
    asyncio.run(main(a.task, a.max_steps))
