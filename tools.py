"""
Tools available to the ReAct agent.

Each tool is a plain function wrapped with @tool so the agent knows its name,
description, and argument schema. These tools are all FREE (no API keys) so the
agent works offline and deploys for free.

Tools:
  - web_search    : live web search (DuckDuckGo, no key)
  - wiki          : Wikipedia summary lookup
  - calculator    : safe math evaluation (numexpr)
  - kb_query      : search a local knowledge base (reuses Project 1's RAG store)
"""
from __future__ import annotations

from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from langchain_core.tools import tool  # noqa: E402


@tool
def web_search(query: str) -> str:
    """Search the web (DuckDuckGo) for recent or factual information.

    Use for current events, facts, or anything not in the knowledge base.
    Args:
        query: a concise web search query.
    """
    from duckduckgo_search import DDGS

    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=3))
    if not results:
        return "No web results found."
    out = []
    for r in results:
        out.append(f"- {r.get('title', '')}: {r.get('body', '')}")
    return "\n".join(out)


@tool
def wiki(query: str) -> str:
    """Look up a concise summary on Wikipedia.

    Best for definitions, people, places, concepts, and historical facts.
    Args:
        query: the topic to look up.
    """
    import wikipedia

    try:
        summary = wikipedia.summary(query, sentences=3, auto_suggest=False)
        return summary
    except wikipedia.exceptions.DisambiguationError as e:
        options = ", ".join(e.options[:5])
        return f"Ambiguous topic. Try one of: {options}"
    except wikipedia.exceptions.PageError:
        return "No Wikipedia page found for that query."


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression safely.

    Use for arithmetic, unit conversions, percentages, etc.
    Args:
        expression: a math expression, e.g. "235 * 0.18" or "sqrt(144) + 2".
    """
    import numexpr

    try:
        result = numexpr.evaluate(expression).item()
        return f"{expression} = {result}"
    except Exception as e:  # noqa: BLE001
        return f"Could not evaluate '{expression}': {e}"


@tool
def kb_query(query: str) -> str:
    """Search the local knowledge base (uploaded documents) for grounded info.

    Use this for questions about documents the user has ingested. If empty,
    tell the user to upload documents first.
    Args:
        query: the question or topic to search the knowledge base for.
    """
    # Optional integration with the companion RAG repo
    # (https://github.com/vishal-04-singh/rag-knowledge-assistant).
    # If it's not cloned alongside, the tool degrades gracefully.
    rag_path = Path(__file__).resolve().parent.parent / "rag-knowledge-assistant"
    try:
        if str(rag_path) not in sys.path:
            sys.path.insert(0, str(rag_path))
        from vector_store import VectorStore  # noqa: E402
    except ImportError:
        return (
            "Knowledge base not available. Clone the companion RAG repo "
            "(rag-knowledge-assistant) alongside this one to enable document search."
        )

    store = VectorStore()
    if store.count() == 0:
        return ("The knowledge base is empty. The user should ingest documents "
                "in the RAG Knowledge Assistant first.")
    hits = store.query(query, top_k=3)
    if not hits:
        return "Nothing relevant found in the knowledge base."
    out = []
    for chunk, _dist in hits:
        out.append(f"[{chunk.citation}] {chunk.text}")
    return "\n\n".join(out)


ALL_TOOLS = [web_search, wiki, calculator, kb_query]
