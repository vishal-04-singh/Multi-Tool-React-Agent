# 🤖 Multi-Tool ReAct Agent

An **AI agent** that reasons about *which tools to use and in what order* to
answer multi-step questions — built with **LangGraph + LangChain** using the
ReAct (reason + act) loop and native **tool calling**.

> **JD coverage:** AI agents · agent workflows · tool calling · structured
> outputs · copilots

---

## How it works

```
user question
     │
     ▼
┌─────────────────────────────────────────────┐
│  ReAct agent (LangGraph)                     │
│   1. THINK: what do I need to find out?      │
│   2. ACT:   pick a tool + call it            │  ◄──┐
│   3. OBSERVE the tool's output               │     │ loop
│   4. repeat until enough info, then answer   │  ───┘
└─────────────────────────────────────────────┘
     │
     ▼
final answer + full tool trace (structured)
```

The agent loops through **Think → Act → Observe** until it has enough
information, then produces a final answer. The whole trace (which tools it
called, with what arguments, and what they returned) is captured as structured
output — so you can see the agent's reasoning, not just the answer.

## Tools (all free, no API keys)

| Tool           | Purpose                                            |
| -------------- | -------------------------------------------------- |
| `web_search` | Live web search via DuckDuckGo                     |
| `wiki`       | Wikipedia summaries                                |
| `calculator` | Safe math evaluation (numexpr)                     |
| `kb_query`   | Searches a companion RAG knowledge base (optional) |

`kb_query` can optionally integrate with the companion
[`rag-knowledge-assistant`](https://github.com/vishal-04-singh/rag-knowledge-assistant)
repo — if cloned alongside this one, the agent can ground answers in documents
the user has ingested, demonstrating RAG + agent integration. Without it, the
agent works standalone with `web_search`, `wiki`, and `calculator`.

---

## Run it

```bash
# from repo root, venv active
streamlit run app.py
```

### Headless

```bash
python agent.py "What is 15% of the population of Canada?"
```

## Files

| File         | Responsibility                                                  |
| ------------ | --------------------------------------------------------------- |
| `tools.py` | Tool definitions (`@tool`-wrapped): web, wiki, calc, kb_query |
| `agent.py` | LangGraph ReAct agent + provider-portable LLM + step tracing    |
| `app.py`   | Streamlit UI: question → live tool trace → final answer       |

## Try asking

- "What is the square root of the population of Canada, rounded down?" *(calc + wiki)*
- "Who wrote 'The Three-Body Problem' and what award did it win?" *(wiki)*
- "Summarize what Wikipedia says about RAG, then compute 15% of 4299." *(wiki + calc)*

---

## My exact contribution

- Designed the tool set and wrote each tool as an isolated, documented function
  with a clear argument schema (so the LLM knows when and how to call them).
- Built the ReAct agent with LangGraph's `create_react_agent`, binding the
  OpenAI-compatible ChatOpenAI model so the agent runs on Ollama locally and
  Groq when deployed — same code.
- Implemented tool-call **tracing**: every Think→Act→Observe step is captured
  (tool name, arguments, output) and returned as structured output alongside the
  final answer, making the agent's reasoning inspectable.
- Integrated the knowledge-base tool with Project 1's vector store so the agent
  can ground answers in ingested documents.

## Tech stack

`langgraph` · `langchain` · `langchain-openai` · `duckduckgo-search` ·
`wikipedia` · `numexpr` · `streamlit`
# Multi-Tool-React-Agent
