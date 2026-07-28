"""
Multi-tool ReAct agent built with LangGraph + LangChain.

The agent reasons about which tool(s) to call and in what order to answer a
question, demonstrating **agent workflows** and **tool calling** (both explicit
JD requirements).

It reuses the shared provider-agnostic LLM layer (llm_config), so the same agent
runs on Ollama locally and Groq when deployed.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langgraph.prebuilt import create_react_agent  # noqa: E402

from llm_config import get_provider, get_model, describe  # noqa: E402
from tools import ALL_TOOLS  # noqa: E402


SYSTEM_PROMPT = (
    "You are a helpful research assistant with access to tools. "
    "Break multi-step questions into sub-tasks and decide which tool(s) to use. "
    "Always cite where information came from. If a tool fails or returns nothing, "
    "try another approach rather than guessing. When you have enough information, "
    "give a concise final answer."
)


def _build_chat_model() -> BaseChatModel:
    """Construct a LangChain ChatModel bound to the active provider.

    Both Ollama and Groq are OpenAI-compatible, so we use ChatOpenAI with a
    provider-specific base_url + api_key. This keeps the agent portable.
    """
    from langchain_openai import ChatOpenAI

    provider = get_provider()

    if provider == "ollama":
        return ChatOpenAI(
            model=get_model(),
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            temperature=0.2,
        )

    # groq
    import os
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to .env "
            "(free key: https://console.groq.com/keys)"
        )
    return ChatOpenAI(
        model=get_model(),
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        temperature=0.2,
    )


def get_agent():
    """Create (and cache) the ReAct agent with all tools bound."""
    model = _build_chat_model()
    return create_react_agent(model, ALL_TOOLS, prompt=SYSTEM_PROMPT)


def run(question: str, stream: bool = False) -> dict[str, Any]:
    """Run the agent on a question and return the final message + step trace.

    Returns:
        {
          "answer": str,            # final assistant message text
          "steps": list[dict],      # each tool call: {tool, input, output}
          "llm": str,               # provider/model descriptor
        }
    """
    agent = get_agent()
    inputs = {"messages": [SystemMessage(content=SYSTEM_PROMPT),
                           HumanMessage(content=question)]}

    steps: list[dict[str, Any]] = []
    final_answer = ""

    config = {"recursion_limit": 20}
    if stream:
        # stream events so a UI can show the agent "thinking"
        for event in agent.stream(inputs, config=config, stream_mode="updates"):
            steps.extend(_extract_steps(event))
            final_answer = _extract_final(event, final_answer)
    else:
        result = agent.invoke(inputs, config=config)
        steps = _trace_from_messages(result["messages"])
        final_answer = result["messages"][-1].content

    return {"answer": final_answer, "steps": steps, "llm": describe()}


# ---------------------------------------------------------------------------
# Tracing helpers — turn LangGraph messages into a human-readable tool trace
# ---------------------------------------------------------------------------
def _extract_steps(event: dict) -> list[dict]:
    steps = []
    for node_name, node_out in event.items():
        for msg in node_out.get("messages", []):
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    steps.append({
                        "tool": tc["name"],
                        "input": tc["args"],
                        "output": "(in progress)",
                    })
            # tool return message
            tname = getattr(msg, "name", None)
            if tname and msg.type == "tool":
                if steps and steps[-1]["tool"] == tname:
                    steps[-1]["output"] = msg.content
    return steps


def _extract_final(event: dict, prev: str) -> str:
    for node_out in event.values():
        for msg in node_out.get("messages", []):
            if msg.type == "ai" and not getattr(msg, "tool_calls", None):
                if msg.content:
                    return msg.content
    return prev


def _trace_from_messages(messages) -> list[dict]:
    steps = []
    pending = {}
    for msg in messages:
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                pending[tc["id"]] = {
                    "tool": tc["name"],
                    "input": tc["args"],
                    "output": "",
                }
        if getattr(msg, "type", "") == "tool" and msg.tool_call_id in pending:
            pending[msg.tool_call_id]["output"] = msg.content
    for v in pending.values():
        steps.append(v)
    return steps


if __name__ == "__main__":
    import json
    q = " ".join(sys.argv[1:]) or "Who won the most recent FIFA World Cup and in what year?"
    print(f"Q: {q}\nProvider: {describe()}\n")
    out = run(q, stream=False)
    print("=== Tool trace ===")
    for s in out["steps"]:
        print(f"  → {s['tool']}({s['input']})")
        print(f"    {str(s['output'])[:200]}")
    print("\n=== Answer ===")
    print(out["answer"])
