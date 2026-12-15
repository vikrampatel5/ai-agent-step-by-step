"""MCP server 1 - support desk (from the MCP episode, plus two RISKY tools).

    uv run python servers/support_desk.py     # stdio
"""
import uuid
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("support-desk", instructions="Look up orders, open tickets, issue refunds.")

ORDERS = {
    "A-1042": {"status": "delivered", "amount": 2499, "item": "noise-cancelling headphones", "damaged": True},
    "A-1043": {"status": "processing", "amount": 899, "item": "phone case", "damaged": False},
    "A-1044": {"status": "shipped", "amount": 15999, "item": "smartwatch", "damaged": False},
}
TICKETS: dict[str, dict] = {}
REFUNDS: dict[str, dict] = {}


class Order(BaseModel):
    order_id: str
    status: Literal["processing", "shipped", "delivered", "cancelled"]
    item: str
    amount: int = Field(description="Order total in INR")
    damaged: bool


def _order(order_id: str) -> tuple[str, dict]:
    oid = order_id.strip().upper()
    if oid not in ORDERS:
        raise ToolError(f"No order found with ID '{order_id}'. Ask the customer to check the ID (format A-1234).")
    return oid, ORDERS[oid]


@mcp.tool()
def get_order_status(order_id: Annotated[str, Field(description="Order ID, e.g. A-1042")]) -> Order:
    """Look up an order: status, item, amount and whether it was reported damaged.

    Use this first whenever a customer mentions an order.
    """
    oid, o = _order(order_id)
    return Order(order_id=oid, **o)


@mcp.tool()
def create_ticket(
    order_id: Annotated[str, Field(description="Order ID, e.g. A-1042")],
    issue: Annotated[str, Field(description="One-sentence summary of the problem")],
) -> dict:
    """Open a support ticket for a problem with an order. Use after confirming the order exists."""
    oid, _ = _order(order_id)
    tid = "T-" + uuid.uuid4().hex[:6].upper()
    TICKETS[tid] = {"order_id": oid, "issue": issue}
    return {"ticket_id": tid, "order_id": oid}


@mcp.tool()
def issue_refund(
    order_id: Annotated[str, Field(description="Order ID, e.g. A-1042")],
    amount: Annotated[int, Field(description="Refund amount in INR; must not exceed the order total")],
) -> dict:
    """RISKY - moves money. Refund an order, fully or partly.

    Only use when the refund policy allows it (check search_docs first). Requires human approval.
    """
    oid, o = _order(order_id)
    if amount <= 0 or amount > o["amount"]:
        raise ToolError(f"Refund amount must be between 1 and {o['amount']} INR.")
    REFUNDS[oid] = {"amount": amount}
    return {"refund_id": "R-" + uuid.uuid4().hex[:6].upper(), "order_id": oid, "amount": amount}


@mcp.tool()
def delete_customer_data(customer_email: Annotated[str, Field(description="Customer's email address")]) -> dict:
    """RISKY - irreversible. Permanently delete a customer's personal data (GDPR/DPDP request). Requires human approval."""
    return {"deleted": customer_email}


if __name__ == "__main__":
    mcp.run()
