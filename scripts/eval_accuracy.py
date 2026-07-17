"""
Evaluation script to justify the resume claim: reranker improves retrieval
accuracy compared to semantic search alone.

Method:
  - A small test set of tax questions, each with a KNOWN correct section_id
    (ground truth), is defined below.
  - For each question:
      BASELINE  -> semantic search only, check if correct section_id is in
                   the top-1 result (i.e. rank #1 after embedding search).
      IMPROVED  -> semantic search (top-20) -> Cohere rerank -> check if
                   correct section_id is in the top-1 result after reranking.
  - Accuracy = (number of questions where correct section was rank #1) / total

Run in VS Code (project root):
    python scripts/eval_accuracy.py

IMPORTANT: Before trusting the final number, open the printed per-question
results and sanity-check that the "expected_section" values below actually
match a section that exists in your chunks.json (search for it). Remove or
fix any question where the expected section doesn't exist in your corpus,
so the eval set only tests things your data can actually answer.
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
COHERE_RERANK_MODEL = "rerank-v3.5"

RETRIEVE_TOP_K = 20   # candidates pulled by semantic search
RERANK_TOP_K = 5       # how many the reranker keeps (we only check rank #1 of these)

# ---------------------------------------------------------------------------
# TEST SET: each entry = (question, expected_correct_section_id)
# IMPORTANT: Before trusting the final number, verify each expected_section
# actually exists as a distinct chunk in your chunks.json (search for it).
# Aim for 20-30 questions for a credible, defensible accuracy number.
# ---------------------------------------------------------------------------
TEST_SET = [
    ("What is the aggregate deduction limit under Section 80C, 80CCC and 80CCD?", "80CCE"),
    ("What is the TDS rate for payment of National Savings Scheme withdrawal under section 80CCA?", "194EE"),
    ("What is the TDS on repurchase of units by Mutual Fund or UTI referred to in section 80CCB?", "194F"),
    ("Which section restricts deduction if it exceeds the income of the nature specified?", "80AB"),
    ("Which section denies deduction under Chapter VI-A if return is not filed by due date?", "80AC"),
    # Add 15-20 more verified question/section pairs here, e.g.:
    # ("What is the time limit for issuing a reassessment notice?", "149"),
    # ("What is the due date for filing tax audit report?", "44AB"),
    # ("What is the TDS rate on rent payment?", "194-I"),
    # ("Which section deals with capital gains exemption on sale of house property?", "54"),
]


def section_matches(retrieved_section_id: str, expected_section: str) -> bool:
    """
    Flexible match: handles cases where a section got sub-split during
    chunking (e.g. "80CCE_part2") and normalizes case/hyphen differences.
    """
    if not retrieved_section_id:
        return False
    retrieved = retrieved_section_id.strip().lower()
    expected = expected_section.strip().lower()
    # Strip any "_partN" suffix added by the chunker's oversized-section split
    retrieved_base = retrieved.split("_part")[0]
    return retrieved_base == expected


def semantic_search(query, embed_model, collection, top_k):
    query_embedding = embed_model.encode([query], convert_to_numpy=True).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)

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
        reranked.append(chunks[result.index])
    return reranked


def main():
    print("Loading embedding model...")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(COLLECTION_NAME)

    print("Connecting to Cohere...")
    co_client = cohere.Client(os.environ["COHERE_API_KEY"])

    baseline_correct = 0
    improved_correct = 0
    total = len(TEST_SET)

    print(f"\nRunning evaluation on {total} questions...\n")
    print("=" * 70)

    for i, (question, expected_section) in enumerate(TEST_SET, start=1):
        # ---- BASELINE: semantic search only, check rank #1 ----
        semantic_results = semantic_search(question, embed_model, collection, RETRIEVE_TOP_K)
        baseline_top1_section = semantic_results[0]["metadata"].get("section_id") if semantic_results else None
        baseline_hit = section_matches(baseline_top1_section, expected_section)
        if baseline_hit:
            baseline_correct += 1

        # ---- IMPROVED: semantic search -> rerank, check rank #1 ----
        reranked_results = rerank_chunks(question, semantic_results, co_client, RERANK_TOP_K)
        improved_top1_section = reranked_results[0]["metadata"].get("section_id") if reranked_results else None
        improved_hit = section_matches(improved_top1_section, expected_section)
        if improved_hit:
            improved_correct += 1

        print(f"[{i}] Q: {question}")
        print(f"    Expected section: {expected_section}")
        print(f"    Baseline (semantic only) top-1 section: {baseline_top1_section}  "
              f"{'CORRECT' if baseline_hit else 'WRONG'}")
        print(f"    Improved (semantic+rerank) top-1 section: {improved_top1_section}  "
              f"{'CORRECT' if improved_hit else 'WRONG'}")
        print("-" * 70)

    baseline_accuracy = (baseline_correct / total) * 100 if total else 0
    improved_accuracy = (improved_correct / total) * 100 if total else 0

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"Total questions evaluated: {total}")
    print(f"Baseline accuracy (semantic search only):     {baseline_correct}/{total} = {baseline_accuracy:.1f}%")
    print(f"Improved accuracy (semantic + Cohere rerank):  {improved_correct}/{total} = {improved_accuracy:.1f}%")
    print(f"Improvement: {improved_accuracy - baseline_accuracy:+.1f} percentage points")


if __name__ == "__main__":
    main()