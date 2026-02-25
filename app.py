import os
from typing import List
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_ollama import ChatOllama
from htmlTemplates import css, bot_template, user_template, source_badge_html
from crag_chain import crag_retrieve


class HybridRetriever(BaseRetriever):
    """Combines FAISS (semantic) and BM25 (keyword) retrievers using
    Reciprocal Rank Fusion (RRF) to merge and re-rank results."""

    faiss_retriever: BaseRetriever
    bm25_retriever: BaseRetriever
    faiss_weight: float = 0.5
    bm25_weight: float = 0.5
    k: int = 4

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        # Get results from both retrievers
        faiss_docs = self.faiss_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)

        # Reciprocal Rank Fusion scoring
        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}
        rrf_k = 60  # standard RRF constant

        for rank, doc in enumerate(faiss_docs):
            doc_id = doc.page_content
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + self.faiss_weight / (rrf_k + rank + 1)
            doc_map[doc_id] = doc

        for rank, doc in enumerate(bm25_docs):
            doc_id = doc.page_content
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + self.bm25_weight / (rrf_k + rank + 1)
            doc_map[doc_id] = doc

        # Sort by fused score (descending) and return top-k
        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
        return [doc_map[doc_id] for doc_id in sorted_ids[: self.k]]


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            text += page_text
    return text


def get_text_chunks(text):
    if not text:
        return []

    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_text(text)
    return chunks

@st.cache_resource
def load_embeddings_model():
    """Load and cache the embedding model so it's only downloaded/initialized once."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def get_hybrid_retriever(text_chunks, vector_weight=0.5):
    """Create a hybrid retriever combining FAISS (semantic) and BM25 (keyword) search."""
    # Semantic search via FAISS
    embeddings = load_embeddings_model()
    faiss_store = FAISS.from_texts(text_chunks, embeddings)
    faiss_retriever = faiss_store.as_retriever(search_kwargs={"k": 4})

    # Keyword search via BM25
    bm25_retriever = BM25Retriever.from_texts(text_chunks)
    bm25_retriever.k = 4

    # Combine both with RRF scoring
    hybrid_retriever = HybridRetriever(
        faiss_retriever=faiss_retriever,
        bm25_retriever=bm25_retriever,
        faiss_weight=vector_weight,
        bm25_weight=1 - vector_weight,
        k=4,
    )
    return hybrid_retriever


# ── Model definitions ──────────────────────────────────────────────
MODEL_OPTIONS = {
    "GLM-5 (Cloud)": {
        "model": "glm-5:cloud",
        "base_url": "https://ollama.com",
        "temperature": 0.7,
        "client_kwargs": {
            "headers": {
                "Authorization": f"Bearer {os.getenv('OLLAMA_API_KEY')}"
            }
        },
    },
    "Qwen2.5-1.5B (Local)": {
        "model": "qwen2.5:1.5b",
        "base_url": "http://localhost:11434",
        "temperature": 0.7,
    },
}


def get_llm(model_choice: str = "GLM-5 (Cloud)"):
    """Create the ChatOllama LLM instance for the chosen model."""
    config = MODEL_OPTIONS[model_choice]
    return ChatOllama(**config)


def handle_userinput(user_question):
    if st.session_state.retriever is None:
        st.warning("Please upload and process PDFs first!")
        return

    retriever = st.session_state.retriever
    llm = st.session_state.llm
    chat_history = st.session_state.chat_history or []
    enable_crag = st.session_state.get("enable_crag", True)

    # Flatten chat_history into a list of strings for the CRAG chain
    flat_history = []
    for pair in chat_history:
        flat_history.append(pair["user"])
        flat_history.append(pair["answer"])

    with st.spinner("🔍 Grading documents & generating answer…" if enable_crag else "Generating answer…"):
        result = crag_retrieve(
            question=user_question,
            retriever=retriever,
            llm=llm,
            chat_history=flat_history,
            enable_crag=enable_crag,
        )

    # Append to session chat history
    chat_history.append({
        "user": user_question,
        "answer": result["answer"],
        "source": result["source"],
    })
    st.session_state.chat_history = chat_history

    # Render full chat history
    for entry in chat_history:
        st.write(
            user_template.replace("{{MSG}}", entry["user"]),
            unsafe_allow_html=True,
        )
        badge = source_badge_html(entry["source"])
        st.write(
            bot_template.replace("{{MSG}}", entry["answer"]).replace("{{BADGE}}", badge),
            unsafe_allow_html=True,
        )


def main():
    load_dotenv()
    st.set_page_config(page_title="Chat with Multiple PDF", page_icon=":books:")
    st.write(css, unsafe_allow_html=True)

    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "llm" not in st.session_state:
        st.session_state.llm = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    st.header("Chat with Multiple PDFs :books:")
    user_question = st.text_input("Ask a question about your document")
    if user_question:
        handle_userinput(user_question)

    with st.sidebar:
        st.subheader("🤖 Model")
        model_choice = st.radio(
            "Select LLM",
            options=list(MODEL_OPTIONS.keys()),
            index=0,
            help="GLM-5 = cloud (needs API key & internet) · Qwen2.5 = runs locally via Ollama",
        )

        st.divider()
        st.subheader("Your Documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs Here and click on Process", accept_multiple_files=True
        )

        st.divider()
        st.subheader("Search Settings")
        vector_weight = st.slider(
            "🔍 Semantic vs Keyword Balance",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
            help="0.0 = Pure Keyword (BM25) | 1.0 = Pure Semantic (FAISS)",
        )

        st.divider()
        st.subheader("CRAG Settings")
        enable_crag = st.toggle(
            "🛡️ Enable Self-Correction (CRAG)",
            value=True,
            help="When ON, a Grader checks document relevance. "
                 "Irrelevant results trigger a Web Search fallback.",
        )
        st.session_state.enable_crag = enable_crag

        if enable_crag:
            st.caption(
                "📄 **PDF** — answer from your uploaded documents\n\n"
                "🌐 **Web** — answer from DuckDuckGo web search"
            )

        if st.button("Process"):
            if not pdf_docs:
                st.warning("Please upload at least one PDF.")
                return

            with st.spinner("Processing"):
                raw_text = get_pdf_text(pdf_docs)

                text_chunks = get_text_chunks(raw_text)

                # Create hybrid retriever (FAISS + BM25)
                retriever = get_hybrid_retriever(text_chunks, vector_weight)

                # Store retriever and LLM in session state
                st.session_state.retriever = retriever
                st.session_state.llm = get_llm(model_choice)
                st.session_state.chat_history = []
                st.success("Processing complete! You can now ask questions.")


if __name__ == "__main__":
    main()
