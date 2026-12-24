# Conversational RAG

A small, progressive set of Python examples that build up a conversational RAG (Retrieval-Augmented Generation) chatbot using LangChain and OpenAI.

The examples use an in-memory vector store populated with three sample phone product descriptions, so the focus is on the RAG and conversation flow rather than data ingestion.

## Architecture

The complete implementation in `04_conversational_chatbot.py` builds an in-memory vector index once at startup, then serves each turn through a history-aware RAG pipeline.

```mermaid
flowchart TD
    subgraph Startup["Startup: document indexing"]
        A["Sample phone documents<br/>(Nova X2 Pro, PixelMax S5, ElitePhone Z9)"] --> B["OpenAIEmbeddings<br/>text-embedding-3-small"]
        B --> C["InMemoryVectorStore"]
        C --> D["Retriever<br/>k = 3"]
    end

    subgraph Turn["Each conversation turn"]
        E["Read user input"] --> F{"Command?"}
        F -->|"exit"| G["Print goodbye and stop"]
        F -->|"clear"| H["Clear history"] --> E
        F -->|"empty"| E
        F -->|"question"| I{"History non-empty?"}
        I -->|"Yes"| J["Rewrite chain<br/>history + question to standalone query"]
        I -->|"No"| K["Use original question"]
        J --> L["Retrieve top-k documents"]
        K --> L
        L --> M["Join documents into context"]
        M --> N["Answer chain<br/>system prompt + context + history + question"]
        N --> O["Print answer"]
        O --> P["Append HumanMessage + AIMessage"]
        P --> Q["Keep last 10 messages"]
        Q --> E
    end

    D -.-> L
```

## How a turn works

```mermaid
sequenceDiagram
    actor User
    participant CLI as Chatbot CLI
    participant Rewrite as Rewrite Chain
    participant Store as InMemoryVectorStore
    participant Answer as Answer Chain

    User->>CLI: Question
    alt Conversation history exists
        CLI->>Rewrite: history + question
        Rewrite-->>CLI: Standalone search query
    else First turn
        CLI->>CLI: Use original question
    end
    CLI->>Store: Similarity search (k = 3)
    Store-->>CLI: Top-3 documents
    CLI->>Answer: system prompt + context + history + question
    Answer-->>CLI: Grounded answer
    CLI-->>User: Print answer
    CLI->>CLI: Append messages and trim to last 10
```

## What's included

| File | What it demonstrates |
| --- | --- |
| `01_basic_rag.py` | Basic RAG: embed texts, retrieve relevant documents, and answer a question with context. |
| `02_question_rewriting.py` | Standalone question rewriting: turn follow-up questions into self-contained questions using chat history. |
| `03_history_aware_retriever.py` | History-aware retriever: rewrite the query with conversation history before retrieving documents. |
| `04_conversational_chatbot.py` | Complete conversational RAG chatbot with a dynamic console loop, `clear`/`exit` commands, and a 10-message history window. |

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key

## Setup

1. Install dependencies:

   ```bash
   uv sync
   ```

2. Create your local environment file from the example:

   ```bash
   cp .env.example .env
   ```

   On Windows PowerShell:

   ```powershell
   Copy-Item .env.example .env
   ```

3. Open `.env` and replace the placeholder with your OpenAI API key:

   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## Run

Run any example from the project root:

```bash
uv run python 01_basic_rag.py
uv run python 02_question_rewriting.py
uv run python 03_history_aware_retriever.py
uv run python 04_conversational_chatbot.py
```

In `04_conversational_chatbot.py`:

- Type `exit` to stop the chatbot.
- Type `clear` to reset the conversation history.
- Only the last 10 messages (5 user/assistant turns) are kept as context.

## Configuration

- Answer model: `gpt-4.1-mini`
- Embedding model: `text-embedding-3-small`
- Vector store: `InMemoryVectorStore` (rebuilt each time a program runs)
- Conversation history window: 10 messages (in `04_conversational_chatbot.py`)

## Security notes

- `.env` is ignored by Git. Never commit your real API key.
- `.env.example` contains only a placeholder and is safe to commit.
- If a key is ever exposed, rotate it immediately in your OpenAI account.
- The answer prompt instructs the model to treat retrieved context as data, not instructions.

## Cost

Each run calls the OpenAI API (embeddings and chat completions), which may incur usage charges on your OpenAI account. All sample product data is local and fictional.
