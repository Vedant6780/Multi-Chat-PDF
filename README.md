# 📚 Multi-PDF Chat with CRAG

A Streamlit-based chatbot that lets you upload multiple PDF documents and ask questions about their content. It uses **Corrective RAG (CRAG)** — a self-correcting retrieval pipeline that grades document relevance and automatically falls back to web search when your PDFs don't contain the answer.

## Features

- **Multi-PDF Upload** — Upload and process multiple PDFs at once.
- **Hybrid Retrieval** — Combines FAISS (semantic search) and BM25 (keyword search) using Reciprocal Rank Fusion (RRF) for better document retrieval.
- **Corrective RAG (CRAG)** — An LLM grader evaluates each retrieved chunk for relevance. If no relevant chunks are found, the system falls back to DuckDuckGo web search.
- **Dual LLM Support** — Choose between a cloud model (GLM-5) or a local model (Qwen2.5-1.5B via Ollama).
- **Conversational Memory** — Chat history is maintained across questions for context-aware answers.
- **Adjustable Search Settings** — Fine-tune the balance between semantic and keyword search with a slider.

## Prerequisites

- **Python 3.10+**
- **Ollama** — Required for running LLM models. Download from [ollama.com](https://ollama.com).
  - For local mode: pull the Qwen model → `ollama pull qwen2.5:1.5b`
  - For cloud mode: you need an Ollama API key.

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/Multi-PDF-Chat.git
   cd Multi-PDF-Chat
   ```

2. **Create and activate a virtual environment**

   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install streamlit python-dotenv PyPDF2 langchain langchain-community langchain-core langchain-text-splitters langchain-ollama faiss-cpu rank-bm25 sentence-transformers duckduckgo-search
   ```

4. **Set up environment variables**

   Create a `.env` file in the project root:

   ```dotenv
   OLLAMA_API_KEY=your_ollama_api_key_here
   ```

   > The API key is only required if you use the **GLM-5 (Cloud)** model.

## Usage

1. **Start the app**

   ```bash
   streamlit run app.py
   ```

   The app will open in your browser at `http://localhost:8501`.

2. **Select a model** — In the sidebar, choose between:
   - **GLM-5 (Cloud)** — Uses the cloud-hosted GLM-5 model (requires API key and internet).
   - **Qwen2.5-1.5B (Local)** — Runs locally via Ollama (make sure Ollama is running).

3. **Upload PDFs** — Use the sidebar file uploader to upload one or more PDF files.

4. **Click "Process"** — The app will extract text, split it into chunks, and build the hybrid retriever.

5. **Ask questions** — Type your question in the text input at the top and press Enter. The bot will retrieve relevant information and generate an answer.

## Settings

| Setting | Description |
|---|---|
| **Semantic vs Keyword Balance** | Slider (0.0–1.0). `0.0` = pure keyword (BM25), `1.0` = pure semantic (FAISS). Default: `0.5`. |
| **Enable Self-Correction (CRAG)** | Toggle ON/OFF. When enabled, each retrieved chunk is graded for relevance. If none are relevant, the system falls back to web search via DuckDuckGo. |

## How It Works

```
User Question
     │
     ▼
┌─────────────────────┐
│  Hybrid Retriever   │  ← FAISS + BM25 with RRF scoring
│  (PDF chunks)       │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  CRAG Grader (LLM)  │  ← Grades each chunk: relevant? yes/no
└────────┬────────────┘
         │
    ┌────┴─────┐
    │          │
 Relevant   Not Relevant
    │          │
    ▼          ▼
 PDF Docs   DuckDuckGo
    │       Web Search
    │          │
    └────┬─────┘
         │
         ▼
┌─────────────────────┐
│  Answer Generator   │  ← LLM generates answer from context
└─────────────────────┘
```

## Project Structure

```
Multi-PDF-Chat/
├── app.py             # Main Streamlit application
├── crag_chain.py      # CRAG pipeline (grading, web search, answer generation)
├── htmlTemplates.py   # Chat UI HTML/CSS templates
├── .env               # Environment variables (not tracked by git)
├── .gitignore         # Git ignore rules
└── README.md          # This file
```

## License

This project is open source. Feel free to use and modify it.
