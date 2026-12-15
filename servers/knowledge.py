"""MCP server 2 - knowledge base = the agent's LONG-TERM MEMORY.

A tiny keyword search over servers/knowledge_docs/*.md so this repo runs with
no extra setup. In production, swap the body of `search_docs` for the
rag-pipeline-step-by-step repo (vector + keyword search, reranking).

    uv run python servers/knowledge.py     # stdio
"""
import re
from pathlib import Path
from typing import Annotated

from pydantic import Field

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("knowledge", instructions="Search company policy documents.")

DOCS = Path(__file__).parent / "knowledge_docs"
STOP = {"the", "a", "an", "of", "to", "for", "and", "or", "is", "are", "what", "how", "do", "i", "we", "our", "in", "on"}


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def _passages() -> list[tuple[str, str]]:
    out = []
    for path in sorted(DOCS.glob("*.md")):
        for block in path.read_text().split("\n\n"):
            if block.strip() and not block.startswith("# "):
                out.append((path.name, block.strip()))
    return out


@mcp.tool()
def search_docs(
    query: Annotated[str, Field(description="What to look up, e.g. 'refund policy for damaged items'")],
    top_k: Annotated[int, Field(ge=1, le=5)] = 2,
) -> list[dict]:
    """Search company policy documents (refunds, shipping, data deletion) and return the best passages.

    Use this whenever you need a fact about company policy. Never guess policy.
    """
    q = set(_words(query))
    if not q:
        raise ToolError("Query is empty. Describe what you are looking for.")
    scored = []
    for name, text in _passages():
        words = _words(text)
        score = sum(words.count(w) for w in q) / (1 + len(words) ** 0.5)
        if score > 0:
            scored.append((score, name, text))
    scored.sort(reverse=True)
    if not scored:
        return [{"source": None, "text": "No matching policy found."}]
    return [{"source": n, "text": t} for _, n, t in scored[:top_k]]


if __name__ == "__main__":
    mcp.run()
