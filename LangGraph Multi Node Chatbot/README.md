# LangGraph Multi-Node Chatbot

A conversational AI chatbot built with **LangGraph**, **LangChain**, and **Groq**, featuring sentiment-aware routing and a Streamlit web UI.

---

## Features

- **Multi-node LangGraph pipeline** — modular, composable graph architecture
- **LLM-based sentiment analysis** — classifies user input as positive, negative, or neutral
- **Conditional routing** — negative messages are routed to an empathy node automatically
- **Response formatter** — tags every response with detected sentiment
- **Streamlit UI** — clean chat interface with sentiment badges and session history
- **Notebook** — step-by-step exploration in `langgraph.ipynb`

---

## Graph Architecture

```
START
  │
  ▼
preprocess
  │
  ▼
analyze_sentiment
  │
  ├─── (negative) ──► empathy_node ─┐
  │                                  │
  └─── (positive/neutral) ──► chatbot ─┤
                                        │
                                        ▼
                                    formatter
                                        │
                                        ▼
                                       END
```

### Nodes

| Node | Description |
|------|-------------|
| `preprocess` | Strips whitespace from user input |
| `analyze_sentiment` | Uses LLM to classify sentiment (positive / negative / neutral) |
| `chatbot` | General-purpose LLM response |
| `empathy_node` | Empathetic response for negative/upset messages |
| `formatter` | Prefixes response with `[SENTIMENT]` tag |

---

## Project Structure

```
langgraphmultinodes/
├── app.py            # Streamlit web app
├── langgraph.ipynb   # Jupyter notebook (exploration + testing)
└── README.md
```

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/your-username/your-repo.git
cd langgraphmultinodes
```

### 2. Install dependencies

```bash
pip install streamlit langgraph langchain-groq typing-extensions
```

### 3. Add your Groq API key

Open `app.py` and replace the key:

```python
groq_api_key = "your_groq_api_key_here"
```

> Get a free API key at [console.groq.com](https://console.groq.com)

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

### 5. Or explore the notebook

```bash
jupyter notebook langgraph.ipynb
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

## How It Works

1. User sends a message via Streamlit chat input
2. **Preprocess** node cleans the input
3. **Sentiment analysis** node calls the LLM to classify sentiment
4. **Conditional router** sends the message to either `chatbot` or `empathy_node`
5. **Formatter** appends a sentiment tag to the response
6. Response is displayed in the UI with a color-coded badge (🟢 🟡 🔴)
