# Agentic Book Recommender

A *semantic book recommendation engine* and conversational *AI agent* that uses Large Language Models (LLMs) and vector search to find books based on natural language queries, specific categories, and emotional tone.

---

## Overview

This project goes beyond simple keyword matching. By leveraging **LangChain**, **LangGraph**, **ChromaDB**, **Hugging Face embeddings**, and an **agent-style workflow**, it allows users to describe what they want to read in plain English and receive semantically relevant book recommendations. The current app also supports category filtering, emotional-tone filtering, and cross-encoder re-ranking for better results.

Additionally, the system includes an **emotion analysis** feature, allowing users to sort recommendations based on the tone of the book (for example, Happy, Suspenseful, Sad).

---

## Features

* **Agentic Workflow (LangChain / LangGraph):** Uses a ReAct (Reasoning and Acting) agent created via `langchain.agents.create_agent` to route user requests to Python tools (`search_chroma_db`, `filter_by_emotion`).
* **Conversational Memory & Chat UI:** A multi-turn Gradio 5 dashboard (`type="messages"`) with conversation history, category and emotional-tone dropdowns, and a 6×3 book cover gallery.
* **Local Generative Reasoning:** Integrates Llama 3.2 (3B) via Ollama to select tools and explain recommendations using only the top retrieved book summaries (never the full dataset).
* **Semantic Search & Cross-Encoder Re-ranking:** Retrieves candidate books from ChromaDB (`all-MiniLM-L6-v2`), preserves similarity order while deduplicating, filters by category, and re-ranks the top 40 candidates with `ms-marco-MiniLM-L-6-v2`.
* **Emotion Filtering:** Sorts the currently retrieved books by emotional tone (`Happy`, `Surprising`, `Angry`, `Suspenseful`, `Sad`) using precomputed emotion scores. Tone matching is case-insensitive and accepts both `Surprising` and `Surprise`.
* **Zero-Shot Classification:** Uses Hugging Face's `facebook/bart-large-mnli` pipeline (in the data-prep notebook) to assign simplified categories to books missing genre metadata.

---

## Interface Demo

Here is the dashboard in action:

![Dashboard](gif.gif)

---

## How It Works

Each user message flows through a retrieval-first pipeline so the full dataset is **never** sent to Ollama:

1. **Agent Decision (Ollama — Call 1):** `recommend_books()` passes the system prompt, sanitized chat history (`role` / `content`), user query, and dropdown filters to `ChatOllama(model="llama3.2")`, which calls `search_chroma_db(query, category)`.
2. **Vector Search (ChromaDB):** Runs `similarity_search(query, k=500)`, deduplicates ISBNs in similarity rank order, and applies case-insensitive `simple_categories` filtering (when category ≠ `"All"`).
3. **Re-ranking (Cross-Encoder):** Takes the top **40** candidates and scores `(query, "title: description")` pairs with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
4. **Top 16 Selection:** Saves the top **16** books to `CURRENT_BOOKS_DF` (used by the Gradio gallery) and returns only each book's **title and first 15 words of its description** back to the agent.
5. **Optional Emotion Sort:** If an emotion is requested, the agent calls `filter_by_emotion(tone)` to sort those 16 books by `joy` (`Happy`), `surprise` (`Surprising`/`Surprise`), `anger` (`Angry`), `fear` (`Suspenseful`), or `sadness` (`Sad`).
6. **Final Explanation (Ollama):** Llama 3.2 reads the 16 short summaries and generates the chat response, while the UI displays book covers (falling back to `cover_not_found.png` when a thumbnail is missing) and captions.

> **Note on performance:** Semantic search + cross-encoder re-ranking typically finishes in a few seconds. When running `llama3.2` on **CPU only** (no dedicated GPU), most request time comes from Ollama's multiple agent LLM calls per turn — especially the final generation step if the model outputs a long list instead of a 2–3 sentence summary.

---

## Tech Stack

* **Python 3.12**: Current working runtime (via `.venv` managed with `uv`).
* **LangChain 1.x & LangGraph**: ReAct agent (`create_agent`), tool definitions, and retrieval integration.
* **Ollama**: Runs the local `llama3.2` (3B) model for tool calling and explanations.
* **ChromaDB**: Persisted local vector store for semantic search.
* **Hugging Face Transformers & sentence-transformers**: `all-MiniLM-L6-v2` embeddings and `ms-marco-MiniLM-L-6-v2` cross-encoder re-ranking.
* **Gradio 5**: Web-based chat and book gallery UI.
* **Pandas & NumPy**: Data loading, filtering, and sorting.

---

## Project Structure

* `gradio_dashboard.py`: Main entry point for the Gradio web application.
* `recommendation_engine.py`: Core recommendation pipeline, LangChain/LangGraph agent, tools (`search_chroma_db`, `filter_by_emotion`), cross-encoder re-ranking, and tone/category helpers.
* `cover_not_found.png`: Fallback cover image for books with missing thumbnails.
* `data/`: Dataset files (`books.csv`, `books_cleaned.csv`, `books_with_categories.csv`, `books_with_emotions.csv`, `tagged_description.txt`).
* `chroma_db/`: Persisted Chroma vector database (local, gitignored).
* `vector_search.ipynb`: Notebook demonstrating how the vector database is built and queried.
* `text_classification.ipynb`: Notebook showing how missing categories were filled using zero-shot classification.
* `sentiment_analysis.ipynb`: Notebook used to analyze the emotional tone of book descriptions.
* `data_exploration.ipynb`: Initial data cleaning and exploration.
* `requirements.txt`: Pinned runtime dependencies matching the current working environment.

---

## Getting Started

Follow these steps to set up and run the application locally.

### Prerequisites

* **Python 3.12** (tested with CPython 3.12.16)
* **[uv](https://docs.astral.sh/uv/)** (recommended) or standard `pip`
* **[Ollama](https://ollama.com/download)** installed and running locally

### Installation

1.  **Clone the repository:**
    ```powershell
    git clone https://github.com/saumyaketu/book-recommender-llm.git
    cd book-recommender-llm
    ```

2.  **Create a Python 3.12 virtual environment (`.venv`):**
    ```powershell
    uv venv .venv --python 3.12
    .\.venv\Scripts\Activate.ps1
    ```

3.  **Install the dependencies:**
    ```powershell
    # Optional (recommended on CPU-only machines): install CPU PyTorch first
    uv pip install --python .venv\Scripts\python.exe "torch==2.5.1" --index-url https://download.pytorch.org/whl/cpu

    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    ```
    *(If you also want to re-run the data-prep notebooks, install `langchain-community`, `langchain-text-splitters`, `matplotlib`, `seaborn`, `tqdm`, and `jupyter`.)*

4.  **Download the local LLM (from any directory):**
    ```powershell
    ollama pull llama3.2
    ```
    *(Alternatively, run `ollama run llama3.2` to chat with Ollama directly in the terminal; type `/bye` when finished — the Ollama background service stays running.)*

### Running the App

1.  **Ensure Ollama is running** with `llama3.2` available (check with `ollama list`).
2.  **Launch the dashboard from the project root directory** (required because the app uses relative paths for `data/`, `./chroma_db`, and `cover_not_found.png`):
    ```powershell
    .\.venv\Scripts\python.exe gradio_dashboard.py
    ```
3.  **Access the interface:**
    Open the local URL printed in the terminal (usually `http://127.0.0.1:7860`) in your web browser.
4.  **Use the recommender:**
    * **Chat Interface:** Describe the kind of book you want in the **"Ask for a book recommendation:"** box and press Enter or click **Send**.
    * **Filters:** Use the category (`All`, `Children's Fiction`, `Children's Nonfiction`, `Fiction`, `Nonfiction`) and emotional-tone (`All`, `Happy`, `Surprising`, `Angry`, `Suspenseful`, `Sad`) dropdowns on the left.
    * **Follow-ups:** Continue the conversation to refine or re-sort recommendations based on the chat history.

### Troubleshooting

* **Gradio startup crash (`TypeError: argument of type 'bool' is not iterable` in `gradio_client/utils.py`):** Caused by newer `pydantic` versions with `gradio==5.9.1`. Keep `pydantic==2.10.3`, `pydantic-core==2.27.1`, `fastapi==0.115.6`, and `starlette==0.41.3` installed.
* **Connection error when sending a chat message:** Confirm Ollama is running and listening on `http://localhost:11434`, and that `llama3.2` is pulled (`ollama list`).
* **Slow responses on CPU:** Check `ollama ps` to verify model load/device. On CPU-only machines, `llama3.2` (3B) takes longer when generating verbose responses across multiple agent steps.

---

## Data Pipeline

The project follows a structured data pipeline:

1.  **Data Cleaning**: Raw book data is cleaned and processed into `data/books_cleaned.csv`.
2.  **Text Classification**: Missing categories are predicted using zero-shot classification (`facebook/bart-large-mnli`) into `data/books_with_categories.csv`.
3.  **Sentiment Analysis**: Book descriptions are scored for emotional probabilities into `data/books_with_emotions.csv` (5,197 unique books).
4.  **Vector Embedding**: Book descriptions are embedded using `all-MiniLM-L6-v2` and persisted in `chroma_db/`.
5.  **Agentic Retrieval and Ranking**: The agent queries ChromaDB (`k=500`), deduplicates in similarity order, filters by category, re-ranks the top 40 with `ms-marco-MiniLM-L-6-v2`, selects the top 16, and optionally sorts them by emotional tone.

---

## References

The project makes use of the following datasets, models, and libraries:

* **Dataset**: [7k Books Dataset](https://www.kaggle.com/datasets/dylanjcastillo/7k-books-with-metadata)
* **Embeddings Model**: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) - Used for creating vector representations of book descriptions.
* **Re-ranking Model**: [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) - Used for cross-encoder re-ranking of top candidate books.
* **Emotion Classification Model**: [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) - Used for analyzing the emotional tone of the books.
* **Zero-Shot Classification Model**: [facebook/bart-large-mnli](https://huggingface.co/facebook/bart-large-mnli) - Used for predicting missing categories/genres.
* **Libraries**:
    * LangChain
    * LangGraph
    * ChromaDB
    * Gradio
    * Hugging Face Transformers
    * Sentence Transformers
    * Ollama