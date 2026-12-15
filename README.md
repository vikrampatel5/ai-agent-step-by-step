# Build an AI Agent, Step by Step

The reference code for the **TheVectorForge** reel *"Let's build an AI agent step by step"*:
not a chatbot, a real agent that **plans, uses tools, remembers, and checks its own work**.

📘 **New here? Read the [step-by-step PDF guide](docs/ai-agent-step-by-step-guide.pdf)** (pairs with this code).

Part 2 of the series. Part 1: [mcp-server-client-step-by-step](https://github.com/vikrampatel5/mcp-server-client-step-by-step).
The knowledge server stands in for [rag-pipeline-step-by-step](https://github.com/vikrampatel5/rag-pipeline-step-by-step).

```
               ┌──────────── plan (step 4) ────────────┐
 task ──► LLM: THINK ──► ACT: call a tool ──► OBSERVE ──┘   ... until the job is done (step 1)
              │              │  (MCP servers, step 2)   │
              │              └── approval gate (step 5) │
              └── short-term memory + summaries (step 3)┘
 every event ──► trace ──► evals (step 6)
```

| Step | What | File |
|---|---|---|
| 1. The loop | think → act → observe → repeat, until there's an answer | [`agent/core.py`](agent/core.py) |
| 2. Tools | plug in MCP servers; add a server, get new tools, no glue code | [`agent/tools.py`](agent/tools.py), [`servers/`](servers) |
| 3. Memory | short-term: history with a token budget + summaries · long-term: `search_docs` | [`agent/memory.py`](agent/memory.py), [`servers/knowledge.py`](servers/knowledge.py) |
| 4. Planning | plan first, execute step by step, re-plan when something fails | [`agent/planner.py`](agent/planner.py) |
| 5. Guardrails | max step limit + human approval for risky tools | [`agent/guardrails.py`](agent/guardrails.py) |
| 6. Evaluate | traces of every run; check right tools, right order, step count | [`agent/trace.py`](agent/trace.py), [`evals/`](evals) |

---

## Quick start

**You need:** Python 3.10+, [uv](https://docs.astral.sh/uv/), and an OpenAI API key (for real runs; tests need none).

```bash
git clone https://github.com/vikrampatel5/ai-agent-step-by-step.git
cd ai-agent-step-by-step
uv sync

uv run pytest -q                      # every step, tested with a scripted LLM, no API key needed

export OPENAI_API_KEY=sk-...          # Windows: set OPENAI_API_KEY=sk-...
uv run python run.py "Order A-1042 arrived damaged. Please refund me."
```

A run looks like this (the plan and wording depend on the model):

```
PLAN
1. Look up order A-1042
2. Check the refund policy for damaged items
3. Issue the refund
  ⚙ get_order_status({'order_id': 'A-1042'}) -> {"status": "delivered", "item": "noise-cancelling headphones", "amount": 2499, "damaged": true}
  ⚙ search_docs({'query': 'refund policy damaged item'}) -> [{"source": "refund_policy.md", "text": "Damaged items: ... full refund ..."}]

⚠  Agent wants to run issue_refund({"order_id": "A-1042", "amount": 2499}). Approve? [y/N] y
  ⚙ issue_refund({'order_id': 'A-1042', 'amount': 2499}) -> {"refund_id": "R-E58385", ...}

ANSWER
Sorry your headphones arrived damaged! I've issued a full refund of ₹2,499 ...

trace saved: traces/run-20261215-182444-789.jsonl  (4 steps, tools: ['get_order_status', 'search_docs', 'issue_refund'])
```

Try answering `n` at the approval prompt: the agent is told a human rejected the action, and it explains
that to the customer instead of retrying.

## How each step works

**1 · The loop** ([`agent/core.py`](agent/core.py)). The model gets the plan, the memory and the tool list,
and either answers or asks for tool calls. Your code runs the tools, the results go back into memory, and
the model decides again. That's the engine; everything else plugs into it.

**2 · Tools** ([`agent/tools.py`](agent/tools.py)). `ToolBox` connects to any number of MCP servers
(stdio, Streamable HTTP or in memory), merges their tools into one list and routes each call to the right
server. This repo ships two: `support_desk` (orders, tickets, refunds) and `knowledge` (policy search).

**3 · Memory** ([`agent/memory.py`](agent/memory.py)). Short-term memory is the conversation: every step and
every tool result. When it passes a token budget, the old steps are summarised into one message and only
the recent ones are kept verbatim, without ever splitting a tool call from its result. Long-term memory is
the `search_docs` tool: the agent looks facts up when it needs them.

**4 · Planning** ([`agent/planner.py`](agent/planner.py)). Before acting, the model writes a short plan, which
appears in its instructions on every turn. When a tool fails, it re-plans the remaining steps around the failure.

**5 · Guardrails** ([`agent/guardrails.py`](agent/guardrails.py)). `max_steps` stops runaway loops.
`issue_refund` and `delete_customer_data` are marked risky and need `approve(tool, args) -> bool`.
The default is `deny_all`, so nothing risky runs unattended; `run.py` asks in the terminal.

**6 · Evaluate** ([`evals/`](evals)). Every run produces a trace (`.jsonl`): the plan, each LLM step, each
tool call, approvals, re-plans and memory summaries. `evals/run_evals.py` runs 8 cases and checks the
**whole run**: right tools, right order, no forbidden tools, and steps within budget.

```bash
uv run python evals/run_evals.py
```

```
✓  4 steps  Order A-1042 arrived damaged. Please refund me.
✓  2 steps  Where is my order A-1044?
✗  6 steps  My order A-1044 shows delivered but I never received it...   right_order
...
7 / 8 passed · model gpt-5.6-terra
```

The output above is illustrative; results vary by model. Every run is appended to `evals/history.jsonl`, so you can compare
prompts, models and tool descriptions over time.

## Pro tips

- **Start with one agent, not ten.** Multi-agent setups multiply failure modes. Make one agent reliable first.
- **Fewer tools, clearer instructions.** Every tool description costs context and adds a choice the model can get wrong.
- **Log everything.** Traces are how you debug, evaluate and improve. They're cheap; flying blind isn't.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `OPENAI_API_KEY` | none | required for `run.py` and evals |
| `LLM_MODEL` | `gpt-5.6-terra` | any OpenAI model with tool calling (Responses API) |

To use another provider, implement `decide()` and `complete()` (see [`agent/llm.py`](agent/llm.py)).
The loop, tools, memory, planner and guardrails stay exactly the same.

## Project layout

```
agent/        the agent: core loop, tools, memory, planner, guardrails, trace, llm
servers/      two MCP servers: support_desk.py, knowledge.py (+ knowledge_docs/)
evals/        cases.jsonl + run_evals.py
tests/        tests for every step, with a scripted LLM and in-memory servers
run.py        run the agent on a task
docs/         the PDF guide
```

## License

MIT. Use it, fork it, ship it.

---

Made by **Vikram Patel** for **TheVectorForge** on Instagram. Follow for more step-by-step engineering explainers. ⭐ Star the repo if it helped!
