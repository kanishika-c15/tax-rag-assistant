"""
Streamlit UI for the Indian Tax RAG Assistant.

Run in VS Code (project root):
    pip install streamlit --break-system-packages
    streamlit run scripts/app.py

This wraps the same retrieval -> rerank -> generation pipeline used in
query_pipeline.py, but in an interactive web UI.
"""

import os
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
import cohere
from groq import Groq

load_dotenv()

CHROMA_DIR = "db/chroma_store"
COLLECTION_NAME = "tax_rag_chunks"
EMBED_MODEL_NAME = "all-mpnet-base-v2"
COHERE_RERANK_MODEL = "rerank-v3.5"
GROQ_MODEL = "llama-3.3-70b-versatile"

RETRIEVE_TOP_K = 20
RERANK_TOP_K = 5

st.set_page_config(page_title="Indian Tax RAG Assistant", page_icon="📜", layout="wide")


# ---------------------------------------------------------------------------
# Cached resource loaders (so models/clients aren't reloaded on every query)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embed_model():
    return SentenceTransformer(EMBED_MODEL_NAME)


@st.cache_resource(show_spinner="Connecting to ChromaDB...")
def load_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(COLLECTION_NAME)


@st.cache_resource(show_spinner=False)
def load_cohere_client():
    return cohere.Client(os.environ["COHERE_API_KEY"])


@st.cache_resource(show_spinner=False)
def load_groq_client():
    return Groq(api_key=os.environ["GROQ_API_KEY"])


@st.cache_data(show_spinner=False)
def get_available_assessment_years(_collection):
    """Pull distinct assessment_year values present in the collection for the filter dropdown."""
    all_data = _collection.get(include=["metadatas"])
    years = sorted({m.get("assessment_year", "unknown") for m in all_data["metadatas"]})
    return years


# ---------------------------------------------------------------------------
# Pipeline functions (same logic as query_pipeline.py)
# ---------------------------------------------------------------------------
def semantic_search(query, embed_model, collection, top_k, ay_filter=None):
    query_embedding = embed_model.encode([query], convert_to_numpy=True).tolist()
    where_clause = {"assessment_year": ay_filter} if ay_filter and ay_filter != "All" else None

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where_clause,
    )

    chunks = []
    for cid, doc, meta in zip(
        results["ids"][0], results["documents"][0], results["metadatas"][0]
    ):
        chunks.append({"chunk_id": cid, "text": doc, "metadata": meta})
    return chunks


def rerank_chunks(query, chunks, co_client, top_k):
    if not chunks:
        return []
    documents = [c["text"] for c in chunks]
    rerank_response = co_client.rerank(
        model=COHERE_RERANK_MODEL,
        query=query,
        documents=documents,
        top_n=min(top_k, len(documents)),
    )
    reranked = []
    for result in rerank_response.results:
        reranked.append({**chunks[result.index], "relevance_score": result.relevance_score})
    return reranked


def generate_answer(query, reranked_chunks, groq_client):
    context_blocks = []
    for i, chunk in enumerate(reranked_chunks, start=1):
        meta = chunk["metadata"]
        context_blocks.append(
            f"[Source {i} | Section: {meta.get('section_id')} | "
            f"AY: {meta.get('assessment_year')} | File: {meta.get('source_file')}]\n"
            f"{chunk['text']}"
        )
    context = "\n\n".join(context_blocks)

    prompt = f"""You are a tax law assistant. Answer the question below using ONLY the
provided context. Cite the relevant Section number(s) in your answer.

Indian tax law often splits related rules across multiple sections (for example,
one section may list what is eligible, while another section elsewhere imposes
the actual monetary cap on it). If the context contains a section that directly
answers the question - even if it is a different section number than the one
named in the question - synthesize a complete, direct, confident answer using
that information, and explain how it relates to the section named in the
question. Only say the context is insufficient if none of the provided sources
address the question at all.

Context:
{context}

Question: {query}

Answer:"""

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("📜 Indian Tax RAG Assistant")
st.caption(
    "Ask questions about the Income Tax Act, Finance Acts, and CBDT Circulars. "
    "Answers are grounded in retrieved sections using semantic search + Cohere reranking."
)

embed_model = load_embed_model()
collection = load_collection()
co_client = load_cohere_client()
groq_client = load_groq_client()

available_years = get_available_assessment_years(collection)

with st.sidebar:
    st.header("Filters")
    ay_options = ["All"] + available_years
    selected_ay = st.selectbox("Assessment Year", ay_options, index=0)

    st.divider()
    st.header("Pipeline settings")
    top_k_retrieve = st.slider("Chunks retrieved (semantic search)", 5, 40, RETRIEVE_TOP_K)
    top_k_rerank = st.slider("Chunks kept after reranking", 1, 10, RERANK_TOP_K)

    st.divider()
    st.caption("Built with Sentence-Transformers, ChromaDB, Cohere Rerank, and Llama 3.3 70B (Groq).")

query = st.text_input(
    "Ask your tax question:",
    placeholder="e.g. What is the deduction limit under Section 80C?",
)
search_clicked = st.button("Search", type="primary")

if search_clicked and query.strip():
    with st.spinner("Searching relevant sections..."):
        candidates = semantic_search(query, embed_model, collection, top_k_retrieve, selected_ay)

    if not candidates:
        st.warning("No matching chunks found. Try removing the AY filter or rephrasing your question.")
    else:
        with st.spinner("Reranking with Cohere..."):
            reranked = rerank_chunks(query, candidates, co_client, top_k_rerank)

        with st.spinner("Generating answer..."):
            answer = generate_answer(query, reranked, groq_client)

        st.subheader("Answer")
        st.write(answer)

        st.subheader(f"Sources used ({len(reranked)})")
        for rank, chunk in enumerate(reranked, start=1):
            meta = chunk["metadata"]
            header = (
                f"[{rank}] Section {meta.get('section_id')} | "
                f"AY {meta.get('assessment_year')} | "
                f"Relevance: {chunk.get('relevance_score', 0):.3f}"
            )
            with st.expander(header):
                st.caption(f"Source file: {meta.get('source_file')} | Doc type: {meta.get('doc_type')}")
                st.text(chunk["text"])

elif search_clicked:
    st.warning("Please enter a question first.")