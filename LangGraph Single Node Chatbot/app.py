from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict as TypedDictExt
from typing import TypedDict, Annotated
import streamlit as st

st.set_page_config(page_title="LangGraph Demo",
                   page_icon="🔗", layout="centered")


# ---------- LLM ----------
groq_api_key = ""
llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.3-70b-versatile")

# ─────────────────────────────────────────────
# GRAPH 1 — Basic Graph (code.ipynb) — No LLM
# ─────────────────────────────────────────────


class BasicState(TypedDict):
    message: str


def start_node(state: BasicState) -> BasicState:
    return {"message": state["message"] + " → processed by start_node"}


def end_node(state: BasicState) -> BasicState:
    return {"message": state["message"] + " → processed by end_node"}


@st.cache_resource
def build_basic_graph():
    builder = StateGraph(BasicState)
    builder.add_node("start", start_node)
    builder.add_node("end", end_node)
    builder.set_entry_point("start")
    builder.add_edge("start", "end")
    builder.add_edge("end", END)
    return builder.compile()

# ─────────────────────────────────────────────
# GRAPH 2 — LLM Chatbot (code2.ipynb)
# ─────────────────────────────────────────────


class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


def chatbot(state: ChatState):
    return {"messages": llm.invoke(state["messages"])}


@st.cache_resource
def build_chat_graph():
    builder = StateGraph(ChatState)
    builder.add_node("chatbot", chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)
    return builder.compile()


basic_graph = build_basic_graph()
chat_graph = build_chat_graph()

# ─────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────
st.title("🔗 LangGraph Demo")

tab1, tab2 = st.tabs(["📦 Basic Graph (No LLM)", "🤖 LLM Chatbot"])

# ── Tab 1: Basic Graph ──
with tab1:
    st.subheader("Basic Two-Node Graph")
    st.caption(
        "From `code.ipynb` — No LLM. Shows how LangGraph routes state through nodes.")

    st.markdown("""
    **Flow:** `START → start_node → end_node → END`

    Each node appends a tag to your message so you can see exactly how the state flows.
    """)

    user_msg = st.text_input(
        "Enter a message:", placeholder="e.g. Hello LangGraph")

    if st.button("Run Graph", use_container_width=True):
        if user_msg.strip():
            result = basic_graph.invoke({"message": user_msg.strip()})
            st.success("Graph executed successfully!")
            st.markdown("**Output:**")
            st.code(result["message"])

            st.markdown("**Step-by-step trace:**")
            parts = result["message"].split(" → ")
            for i, part in enumerate(parts):
                st.markdown(f"`Step {i}` → **{part}**")
        else:
            st.warning("Please enter a message first.")

# ── Tab 2: LLM Chatbot ──
with tab2:
    st.subheader("Single-Node LLM Chatbot")
    st.caption("From `code2.ipynb` — Single `chatbot` node powered by Groq LLM.")

    st.markdown("**Flow:** `START → chatbot → END`")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Type your message..."):
        st.session_state.chat_history.append(
            {"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = chat_graph.invoke(
                    {"messages": [("user", user_input)]})
                response = result["messages"][-1].content
            st.markdown(response)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": response})
