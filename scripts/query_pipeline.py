# """
# Full RAG query pipeline for the Indian Tax RAG Assistant:

#   1. Semantic retrieval  (Sentence-Transformers + ChromaDB) -> top 20 chunks
#   2. Reranking            (Cohere Rerank API)                -> top 5 chunks
#   3. Answer generation    (LLM, using only the top 5 chunks as context)

# Run in VS Code (project root):
#     pip install cohere python-dotenv --break-system-packages
#     python scripts/query_pipeline.py

# Requires a .env file in the project root with:
#     COHERE_API_KEY=your_key_here

# NOTE: Step 3 (LLM answer generation) below uses Groq's API since that is
# what was used earlier for the Legal RAG Assistant project. If you don't
# have a Groq key yet, sign up free at https://console.groq.com and add
# GROQ_API_KEY=... to your .env file. If you'd rather skip LLM generation for
# now and just see the reranked chunks, set SKIP_GENERATION = True below.
# """

# import os
# from dotenv import load_dotenv
# from sentence_transformers import SentenceTransformer
# import chromadb
# import cohere

# load_dotenv()

# CHROMA_DIR = "db/chroma_store"
# COLLECTION_NAME = "tax_rag_chunks"
# EMBED_MODEL_NAME = "all-mpnet-base-v2"
# COHERE_RERANK_MODEL = "rerank-v3.5"  # Cohere's latest multilingual rerank model

# RETRIEVE_TOP_K = 20   # how many chunks to pull from semantic search
# RERANK_TOP_K = 5      # how many chunks to keep after reranking

# SKIP_GENERATION = False  # set True to only test retrieval + reranking, no LLM call

# # ---- Edit this to test different queries ----
# QUERY = "What is the deduction limit under Section 80C?"
# AY_FILTER = None   # e.g. "2023-24" to filter by assessment year, or None
# # ------------------------------------------------


# def semantic_search(query, embed_model, collection, top_k, ay_filter=None):
#     query_embedding = embed_model.encode([query], convert_to_numpy=True).tolist()
#     where_clause = {"assessment_year": ay_filter} if ay_filter else None

#     results = collection.query(
#         query_embeddings=query_embedding,
#         n_results=top_k,
#         where=where_clause,
#     )

#     chunks = []
#     for cid, doc, meta in zip(
#         results["ids"][0], results["documents"][0], results["metadatas"][0]
#     ):
#         chunks.append({"chunk_id": cid, "text": doc, "metadata": meta})
#     return chunks


# def rerank_chunks(query, chunks, co_client, top_k):
#     documents = [c["text"] for c in chunks]

#     rerank_response = co_client.rerank(
#         model=COHERE_RERANK_MODEL,
#         query=query,
#         documents=documents,
#         top_n=top_k,
#     )

#     reranked = []
#     for result in rerank_response.results:
#         original_chunk = chunks[result.index]
#         reranked.append({
#             **original_chunk,
#             "relevance_score": result.relevance_score,
#         })
#     return reranked


# def generate_answer(query, reranked_chunks):
#     """
#     Uses Groq's Llama 3.3 70B (as used in the Legal RAG Assistant project)
#     to generate a grounded answer using only the reranked chunks as context.
#     """
#     from groq import Groq

#     groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])

#     context_blocks = []
#     for i, chunk in enumerate(reranked_chunks, start=1):
#         meta = chunk["metadata"]
#         context_blocks.append(
#             f"[Source {i} | Section: {meta.get('section_id')} | "
#             f"AY: {meta.get('assessment_year')} | File: {meta.get('source_file')}]\n"
#             f"{chunk['text']}"
#         )
#     context = "\n\n".join(context_blocks)

#     prompt = f"""You are a tax law assistant. Answer the question below using ONLY the
# provided context. Cite the relevant Section number(s) in your answer. If the
# context does not contain enough information to answer, say so clearly.

# Context:
# {context}

# Question: {query}

# Answer:"""

#     response = groq_client.chat.completions.create(
#         model="llama-3.3-70b-versatile",
#         messages=[{"role": "user", "content": prompt}],
#         temperature=0.1,
#     )
#     return response.choices[0].message.content


# def main():
#     print(f"Query: {QUERY}\n")

#     print("Loading embedding model...")
#     embed_model = SentenceTransformer(EMBED_MODEL_NAME)

#     print("Connecting to ChromaDB...")
#     client = chromadb.PersistentClient(path=CHROMA_DIR)
#     collection = client.get_collection(COLLECTION_NAME)

#     print(f"Step 1: Semantic search -> retrieving top {RETRIEVE_TOP_K} chunks...")
#     candidates = semantic_search(QUERY, embed_model, collection, RETRIEVE_TOP_K, AY_FILTER)
#     print(f"  Retrieved {len(candidates)} candidate chunks.")

#     print(f"\nStep 2: Reranking with Cohere -> keeping top {RERANK_TOP_K}...")
#     co_client = cohere.Client(os.environ["COHERE_API_KEY"])
#     reranked = rerank_chunks(QUERY, candidates, co_client, RERANK_TOP_K)

#     print("\nTop reranked chunks:")
#     print("=" * 60)
#     for rank, chunk in enumerate(reranked, start=1):
#         meta = chunk["metadata"]
#         print(f"\n[{rank}] relevance_score: {chunk['relevance_score']:.4f}")
#         print(f"    section: {meta.get('section_id')} | AY: {meta.get('assessment_year')} "
#               f"| source: {meta.get('source_file')}")
#         print(f"    text preview: {chunk['text'][:200]}...")
#     print("\n" + "=" * 60)

#     if SKIP_GENERATION:
#         print("\nSKIP_GENERATION=True, stopping here (no LLM call made).")
#         return

#     print("\nStep 3: Generating answer with LLM...")
#     answer = generate_answer(QUERY, reranked)
#     print("\n" + "=" * 60)
#     print("ANSWER:")
#     print("=" * 60)
#     print(answer)


# if __name__ == "__main__":
#     main()


"""
Full RAG query pipeline for the Indian Tax RAG Assistant:

  1. Semantic retrieval  (Sentence-Transformers + ChromaDB) -> top 20 chunks
  2. Reranking            (Cohere Rerank API)                -> top 5 chunks
  3. Answer generation    (LLM, using only the top 5 chunks as context)

Run in VS Code (project root):
    pip install cohere python-dotenv --break-system-packages
    python scripts/query_pipeline.py

Requires a .env file in the project root with:
    COHERE_API_KEY=your_key_here

NOTE: Step 3 (LLM answer generation) below uses Groq's API since that is
what was used earlier for the Legal RAG Assistant project. If you don't
have a Groq key yet, sign up free at https://console.groq.com and add
GROQ_API_KEY=... to your .env file. If you'd rather skip LLM generation for
now and just see the reranked chunks, set SKIP_GENERATION = True below.
"""

import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
import cohere

load_dotenv()

CHROMA_DIR = "db/chroma_store"
COLLECTION_NAME = "tax_rag_chunks"
EMBED_MODEL_NAME = "all-mpnet-base-v2"
COHERE_RERANK_MODEL = "rerank-v3.5"  # Cohere's latest multilingual rerank model

RETRIEVE_TOP_K = 20   # how many chunks to pull from semantic search
RERANK_TOP_K = 5      # how many chunks to keep after reranking

SKIP_GENERATION = False  # set True to only test retrieval + reranking, no LLM call

# ---- Edit this to test different queries ----
QUERY = "What is the deduction limit under Section 80C?"
AY_FILTER = None   # e.g. "2023-24" to filter by assessment year, or None
# ------------------------------------------------


def semantic_search(query, embed_model, collection, top_k, ay_filter=None):
    query_embedding = embed_model.encode([query], convert_to_numpy=True).tolist()
    where_clause = {"assessment_year": ay_filter} if ay_filter else None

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
    documents = [c["text"] for c in chunks]

    rerank_response = co_client.rerank(
        model=COHERE_RERANK_MODEL,
        query=query,
        documents=documents,
        top_n=top_k,
    )

    reranked = []
    for result in rerank_response.results:
        original_chunk = chunks[result.index]
        reranked.append({
            **original_chunk,
            "relevance_score": result.relevance_score,
        })
    return reranked


def generate_answer(query, reranked_chunks):
    """
    Uses Groq's Llama 3.3 70B (as used in the Legal RAG Assistant project)
    to generate a grounded answer using only the reranked chunks as context.
    """
    from groq import Groq

    groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])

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
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return response.choices[0].message.content


def main():
    print(f"Query: {QUERY}\n")

    print("Loading embedding model...")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(COLLECTION_NAME)

    print(f"Step 1: Semantic search -> retrieving top {RETRIEVE_TOP_K} chunks...")
    candidates = semantic_search(QUERY, embed_model, collection, RETRIEVE_TOP_K, AY_FILTER)
    print(f"  Retrieved {len(candidates)} candidate chunks.")

    print(f"\nStep 2: Reranking with Cohere -> keeping top {RERANK_TOP_K}...")
    co_client = cohere.Client(os.environ["COHERE_API_KEY"])
    reranked = rerank_chunks(QUERY, candidates, co_client, RERANK_TOP_K)

    print("\nTop reranked chunks:")
    print("=" * 60)
    for rank, chunk in enumerate(reranked, start=1):
        meta = chunk["metadata"]
        print(f"\n[{rank}] relevance_score: {chunk['relevance_score']:.4f}")
        print(f"    section: {meta.get('section_id')} | AY: {meta.get('assessment_year')} "
              f"| source: {meta.get('source_file')}")
        print(f"    text preview: {chunk['text'][:200]}...")
    print("\n" + "=" * 60)

    if SKIP_GENERATION:
        print("\nSKIP_GENERATION=True, stopping here (no LLM call made).")
        return

    print("\nStep 3: Generating answer with LLM...")
    answer = generate_answer(QUERY, reranked)
    print("\n" + "=" * 60)
    print("ANSWER:")
    print("=" * 60)
    print(answer)


if __name__ == "__main__":
    main()