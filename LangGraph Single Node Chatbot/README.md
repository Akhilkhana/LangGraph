# LangGraph Single-Node Chatbot

A minimal conversational chatbot built with **LangGraph**, **LangChain**, and **Groq**, with a clean **Streamlit** web UI.

---

## What It Does

- Takes user input via a chat interface
- Passes it through a single LangGraph `chatbot` node
- Returns a response from the Groq LLM (llama-3.3-70b)
- Maintains chat history for the session

---

## Graph Architecture

```
START → chatbot → END
```

Just one node — the LLM handles everything directly.

---

## Project Structure

```
Langgraph/
├── app.py          # Streamlit web app
├── code.ipynb      # Beginner: basic graph structure (no LLM)
├── code2.ipynb     # Intermediate: single-node LLM chatbot
└── README.md
```

---

## Getting Started

### 1. Install dependencies

```bash
pip install streamlit langgraph langchain-groq typing-extensions
```

### 2. Add your Groq API key

Open `app.py` and replace the key:

```python
groq_api_key = "your_groq_api_key_here"
```

> Get a free API key at [console.groq.com](https://console.groq.com)

### 3. Run the app

```bash
streamlit run app.py
```

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| [LangGraph](https://github.com/langchain-ai/langgraph) | Graph-based agent orchestration |
| [LangChain Groq](https://python.langchain.com/docs/integrations/chat/groq) | Groq LLM integration |
| [Groq](https://groq.com) | Fast LLM inference (llama-3.3-70b) |
| [Streamlit](https://streamlit.io) | Web UI |

---

## Single Node vs Multi Node

This is the **single-node** version — simple and straightforward.

| Feature | Single Node (this) | Multi Node |
|---|---|---|
| Nodes | 1 | 5 |
| Sentiment detection | No | Yes (LLM-based) |
| Conditional routing | No | Yes |
| Empathy responses | No | Yes (for negative sentiment) |
| Sentiment badge in UI | No | Yes (🟢 🟡 🔴) |

For the advanced multi-node version, see [`langgraphmultinodes/`](langgraphmultinodes/).
