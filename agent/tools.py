"""Step 2 - TOOLS: don't hardcode them, plug in MCP servers.

ToolBox connects to any number of MCP servers, merges their tools into one list
for the LLM, and routes each call to the server that owns the tool.
Adding a capability = adding a server. No new glue code.
"""
import json
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parent.parent


def stdio(script: str) -> StdioServerParameters:
    """Launch a server script from this repo over stdio."""
    return StdioServerParameters(command=sys.executable, args=[str(ROOT / script)])


@dataclass
class ToolResult:
    output: str
    is_error: bool


class ToolBox:
    def __init__(self, *targets):
        """targets: anything mcp.Client accepts - a URL, StdioServerParameters, or an MCPServer (in memory)."""
        self.targets = targets
        self._stack = AsyncExitStack()
        self._owner: dict[str, Client] = {}
        self.schemas: list[dict] = []

    async def __aenter__(self):
        for target in self.targets:
            client = await self._stack.enter_async_context(Client(target))
            for tool in (await client.list_tools()).tools:
                if tool.name in self._owner:
                    raise ValueError(f"Two servers expose a tool named '{tool.name}'")
                self._owner[tool.name] = client
                self.schemas.append({"name": tool.name, "description": tool.description or "", "parameters": tool.input_schema})
        return self

    async def __aexit__(self, *exc):
        await self._stack.aclose()

    @property
    def names(self) -> list[str]:
        return [s["name"] for s in self.schemas]

    async def call(self, name: str, args: dict) -> ToolResult:
        client = self._owner.get(name)
        if client is None:
            return ToolResult(f"Unknown tool '{name}'. Available: {', '.join(self.names)}", True)
        result = await client.call_tool(name, args)
        if result.structured_content is not None:
            text = json.dumps(result.structured_content)
        else:
            text = "\n".join(b.text for b in result.content if getattr(b, "type", "") == "text")
        return ToolResult(text, bool(result.is_error))
