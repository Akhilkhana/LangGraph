from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from typing import Annotated
from langchain_groq import ChatGroq
import streamlit as st

st.set_page_config(page_title="LangGraph Chatbot", page_icon="🤖")


# ---------- LLM ----------
groq_api_key = ''
llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.3-70b-versatile")

# ---------- State ----------


class State(TypedDict):
    messages: Annotated[list, add_messages]
    sentiment: str

# ---------- Nodes ----------


def preprocess(state: State) -> State:
    state["messages"][-1].content = state["messages"][-1].content.strip()
    return state


def analyze_sentiment(state: State) -> State:
    msg = state["messages"][-1].content
    result = llm.invoke([
        ("system", "Classify the sentiment. Reply with only one word: positive, negative, or neutral."),
        ("user", msg)
    ])
    state["sentiment"] = result.content.strip().lower()
    return state


def chatbot(state: State) -> State:
    return {"messages": llm.invoke(state["messages"])}


def empathy_node(state: State) -> State:
    msg = state["messages"][-1].content
    result = llm.invoke([
        ("system", "The user seems upset or negative. Respond with empathy and helpful support."),
        ("user", msg)
    ])
    return {"messages": result}


def format_response(state: State) -> State:
    last = state["messages"][-1]
    last.content = f"[{state['sentiment'].upper()}] {last.content}"
    return state


def route_by_sentiment(state: State) -> str:
    return "empathy_node" if state.get("sentiment") == "negative" else "chatbot"

# ---------- Build Graph (cached) ----------


@st.cache_resource
def build_graph():
    builder = StateGraph(State)
    builder.add_node("preprocess", preprocess)
    builder.add_node("analyze_sentiment", analyze_sentiment)
    builder.add_node("chatbot", chatbot)
    builder.add_node("empathy_node", empathy_node)
    builder.add_node("formatter", format_response)

    builder.add_edge(START, "preprocess")
    builder.add_edge("preprocess", "analyze_sentiment")
    builder.add_conditional_edges(
        "analyze_sentiment",
        route_by_sentiment,
        {"empathy_node": "empathy_node", "chatbot": "chatbot"}
    )
    builder.add_edge("empathy_node", "formatter")
    builder.add_edge("chatbot", "formatter")
    builder.add_edge("formatter", END)
    return builder.compile()


graph = build_graph()

# ---------- Streamlit UI ----------
st.title("🤖 LangGraph Chatbot")
st.caption("Powered by LangGraph + Groq (llama-3.3-70b)")

# Sentiment badge colors
SENTIMENT_COLOR = {"positive": "🟢", "negative": "🔴", "neutral": "🟡"}

# Initialize chat history in session state
if "history" not in st.session_state:
    st.session_state.history = []  # list of {"role", "content", "sentiment"}

# Display chat history
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            sentiment = msg.get("sentiment", "neutral")
            badge = SENTIMENT_COLOR.get(sentiment, "🟡")
            st.markdown(f"{badge} `{sentiment.upper()}`")
        st.markdown(msg["content"])

# Chat input
if user_input := st.chat_input("Type your message..."):
    # Show user message
    st.session_state.history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Run graph
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            final_state = graph.invoke({"messages": [("user", user_input)]})
            sentiment = final_state["sentiment"]
            # Strip the [SENTIMENT] prefix added by formatter for clean display
            response = final_state["messages"][-1].content
            if response.startswith(f"[{sentiment.upper()}] "):
                response = response[len(f"[{sentiment.upper()}] "):]

        badge = SENTIMENT_COLOR.get(sentiment, "🟡")
        st.markdown(f"{badge} `{sentiment.upper()}`")
        st.markdown(response)

    st.session_state.history.append({
        "role": "assistant",
        "content": response,
        "sentiment": sentiment
    })
