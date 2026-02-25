"""
Corrective RAG (CRAG) — Document Grading + Web Search Fallback.

Pipeline:
  1. Retrieve docs via the hybrid retriever.
  2. Grade each doc for relevance with the LLM.
  3. If any doc is relevant  → answer from those docs.
     If none are relevant   → fall back to DuckDuckGo web search.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.tools import DuckDuckGoSearchResults


# ── Grader ────────────────────────────────────────────────────────────
GRADER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a relevance grader. Given a user question and a "
            "retrieved document, decide whether the document contains "
            "information relevant to answering the question.\n"
            "Reply with ONLY the word 'yes' or 'no'. Nothing else.",
        ),
        (
            "human",
            "Question: {question}\n\nDocument:\n{document}",
        ),
    ]
)


def grade_document(question: str, doc: Document, llm) -> bool:
    """Return True if *doc* is relevant to *question*."""
    chain = GRADER_PROMPT | llm | StrOutputParser()
    verdict = chain.invoke({"question": question, "document": doc.page_content})
    return verdict.strip().lower().startswith("yes")


# ── Web search fallback ──────────────────────────────────────────────
_search_tool = DuckDuckGoSearchResults(num_results=4)


def web_search(query: str) -> list[Document]:
    """Run a DuckDuckGo search and return results as Document objects."""
    raw = _search_tool.invoke(query)
    # DuckDuckGoSearchResults returns a string repr of a list of dicts
    # Parse it into Documents
    if not raw:
        return []
    return [Document(page_content=raw, metadata={"source": "web"})]


# ── Answer generator ─────────────────────────────────────────────────
ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer the user's question using "
            "ONLY the context provided below. If the context is insufficient, "
            "say so honestly.\n\nContext:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def _generate(question: str, docs: list[Document], llm, chat_history: list) -> str:
    """Generate an answer from *docs*."""
    context = "\n\n---\n\n".join(d.page_content for d in docs)

    # Prepend chat history so the model has conversational context
    history_text = ""
    if chat_history:
        pairs = []
        for i in range(0, len(chat_history) - 1, 2):
            pairs.append(f"Human: {chat_history[i]}\nAssistant: {chat_history[i+1]}")
        history_text = "\n".join(pairs) + "\n\n"

    full_context = history_text + context if history_text else context

    chain = ANSWER_PROMPT | llm | StrOutputParser()
    return chain.invoke({"question": question, "context": full_context})


# ── Main CRAG entry-point ────────────────────────────────────────────
def crag_retrieve(
    question: str,
    retriever,
    llm,
    chat_history: list | None = None,
    enable_crag: bool = True,
) -> dict:
    """
    Run the full CRAG pipeline.

    Returns
    -------
    dict  with keys:
        answer  : str   – the generated answer
        source  : str   – "pdf" or "web"
        graded  : list  – per-document grading results (for debugging)
    """
    chat_history = chat_history or []

    # Step 1 — Retrieve
    docs = retriever.invoke(question)

    if not enable_crag:
        # Skip grading, use docs directly
        answer = _generate(question, docs, llm, chat_history)
        return {"answer": answer, "source": "pdf", "graded": []}

    # Step 2 — Grade each document
    graded: list[dict] = []
    relevant_docs: list[Document] = []

    for doc in docs:
        is_relevant = grade_document(question, doc, llm)
        graded.append(
            {
                "content_preview": doc.page_content[:120],
                "relevant": is_relevant,
            }
        )
        if is_relevant:
            relevant_docs.append(doc)

    # Step 3 — Decide source
    if relevant_docs:
        source = "pdf"
        final_docs = relevant_docs
    else:
        source = "web"
        final_docs = web_search(question)

    # Step 4 — Generate answer
    answer = _generate(question, final_docs, llm, chat_history)

    return {"answer": answer, "source": source, "graded": graded}
