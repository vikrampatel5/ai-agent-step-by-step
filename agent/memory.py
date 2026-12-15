"""Step 3 - MEMORY.

Short-term memory = the conversation so far: every step, every tool result.
It fills the context window fast, so when it passes a budget we SUMMARISE the
old steps into one message and keep only the recent ones verbatim.

Long-term memory = the knowledge server's `search_docs` tool (your RAG pipeline).
The agent searches it when it needs facts; nothing is stuffed into context up front.
"""
import json

SUMMARY_INSTRUCTIONS = (
    "Summarise these earlier agent steps in at most 5 bullet points. Keep every fact the agent "
    "will still need: IDs, amounts, tool results, decisions, and anything a tool refused."
)


def estimate_tokens(item: dict) -> int:
    return len(json.dumps(item)) // 4 + 4  # ~4 characters per token is close enough for budgeting


class ShortTermMemory:
    def __init__(self, budget_tokens: int = 3000, keep_last: int = 4):
        self.items: list[dict] = []
        self.budget = budget_tokens
        self.keep_last = keep_last
        self.summaries = 0

    def add(self, item: dict) -> None:
        self.items.append(item)

    @property
    def tokens(self) -> int:
        return sum(estimate_tokens(i) for i in self.items)

    def over_budget(self) -> bool:
        return self.tokens > self.budget

    def _cut_index(self) -> int:
        """Where old ends and recent begins - never between a tool call and its result."""
        cut = max(1, len(self.items) - self.keep_last)
        while cut < len(self.items) and self.items[cut].get("type") == "tool_result":
            cut += 1
        return cut

    def compact(self, llm) -> bool:
        cut = self._cut_index()
        old, recent = self.items[:cut], self.items[cut:]
        if len(old) < 2:
            return False
        summary = llm.complete(SUMMARY_INSTRUCTIONS, json.dumps(old, ensure_ascii=False))
        self.items = [{"role": "user", "content": f"[Summary of earlier steps]\n{summary}"}] + recent
        self.summaries += 1
        return True
