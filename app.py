"""
Multi-Tool ReAct Agent — Streamlit UI.

Ask a multi-step question; watch the agent decide which tools to call.

Run locally:
    streamlit run 02-multi-tool-agent/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_config import describe  # noqa: E402
import agent  # noqa: E402
from tools import ALL_TOOLS  # noqa: E402

st.set_page_config(page_title="Multi-Tool ReAct Agent", page_icon="🤖", layout="wide")

st.title("🤖 Multi-Tool ReAct Agent")
st.caption("An agent that reasons about which tools to use — web search, "
           "Wikipedia, a calculator, and your knowledge base.")

with st.sidebar:
    st.markdown("## ⚙️ Runtime")
    st.caption(describe())
    st.divider()
    st.markdown("## 🧰 Tools available")
    for t in ALL_TOOLS:
        st.markdown(f"**`{t.name}`**")
        st.caption(t.description)
    st.divider()
    st.caption("Tip: the agent can call several tools in one answer. Try "
               "multi-step questions.")

examples = [
    "What is the square root of the population of Canada, rounded down?",
    "Who wrote 'The Three-Body Problem' and what award did it win?",
    "Summarize what Wikipedia says about RAG in AI, then compute 15% of 4299.",
]

question = st.text_input(
    "Ask the agent anything",
    placeholder="e.g. Who founded the company that makes the iPhone, and how old are they?",
)
st.caption("Examples: " + " · ".join(f"“{e[:40]}…”" for e in examples))

if st.button("🚀 Run agent", type="primary", disabled=not question) and question:
    with st.spinner("Agent is thinking and calling tools…"):
        result = agent.run(question, stream=False)

    st.divider()
    st.markdown("### 🪜 Tool trace")
    if result["steps"]:
        for i, s in enumerate(result["steps"], start=1):
            with st.expander(f"{i}. {s['tool']}({s['input']})", expanded=False):
                st.write(s["output"])
    else:
        st.caption("_(no tools were called — the model answered directly)_")

    st.markdown("### 💬 Final answer")
    st.markdown(result["answer"])
    st.caption(f"LLM: `{result['llm']}`")
