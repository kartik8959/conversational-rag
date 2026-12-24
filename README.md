# Conversational RAG

A small, progressive set of Python examples that build up a conversational RAG (Retrieval-Augmented Generation) chatbot using LangChain and OpenAI.

The examples use an in-memory vector store populated with three sample phone product descriptions, so the focus is on the RAG and conversation flow rather than data ingestion.

## Architecture

The complete implementation in `04_conversational_chatbot.py` builds an in-memory vector index once at startup, then serves each turn through a history-aware RAG pipeline.

### 1. Document indexing (startup, once)

```mermaid
%%{init: {"themeVariables": {"fontSize": "16px"}, "flowchart": {"htmlLabels": true, "padding": 18, "wrappingWidth": 300, "useMaxWidth": true}}}%%
flowchart TD
    A["Sample phone documents<br/>(3 products)"] --> B["OpenAI Embeddings<br/>text-embedding-3-small"]
    B --> C["In-Memory Vector Store"]
    C --> D["Retriever<br/>top k = 3"]
```

### 2. Conversation turn (loop)

```mermaid
%%{init: {"themeVariables": {"fontSize": "16px"}, "flowchart": {"htmlLabels": true, "padding": 18, "wrappingWidth": 300, "nodeSpacing": 40, "rankSpacing": 55, "useMaxWidth": true}}}%%
flowchart TD
    E["Read user input"] --> F{"Command?"}
    F -->|"exit"| G["Print goodbye<br/>and stop"]
    F -->|"clear"| H["Clear history"] --> E
    F -->|"empty"| E
    F -->|"question"| I{"History<br/>non-empty?"}
    I -->|"yes"| J["Rewrite Chain<br/>standalone query"]
    I -->|"no"| K["Original question"]
    J --> L["Retriever<br/>top 3 documents"]
    K --> L
    L --> M["Build context<br/>from documents"]
    M --> N["Answer Chain<br/>grounded answer"]
    N --> O["Print answer"]
    O --> P["Append messages<br/>keep last 10"]
    P --> E
```

## How a turn works

```mermaid
%%{init: {"themeVariables": {"fontSize": "16px"}, "sequence": {"useMaxWidth": true, "wrap": true}}}%%
sequenceDiagram
    actor User
    participant CLI as CLI
    participant Rewrite as Rewrite Chain
    participant Store as Vector Store
    participant Answer as Answer Chain

    User->>CLI: Question
    alt History exists
        CLI->>Rewrite: history + question
        Rewrite-->>CLI: standalone query
    else First turn
        CLI->>CLI: use original question
    end
    CLI->>Store: similarity search (k = 3)
    Store-->>CLI: top 3 documents
    CLI->>Answer: context + history + question
    Answer-->>CLI: answer
    CLI-->>User: Print answer
    CLI->>CLI: append messages, keep last 10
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
