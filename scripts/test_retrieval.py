"""
Quick test script to verify semantic retrieval works correctly from the
ChromaDB collection built by build_embeddings.py.

Run in VS Code (project root):
    python scripts/test_retrieval.py

Edit the QUERY and AY_FILTER variables below to try different searches.
"""

from sentence_transformers import SentenceTransformer
import chromadb

CHROMA_DIR = "db/chroma_store"
COLLECTION_NAME = "tax_rag_chunks"
MODEL_NAME = "all-mpnet-base-v2"

# ---- Edit these to test different queries ----
QUERY = "What is the deduction limit under Section 80C?"
AY_FILTER = None          # e.g. "2023-24" to filter by assessment year, or None for no filter
TOP_K = 5                 # how many chunks to retrieve
# ------------------------------------------------


def main():
    print(f"Loading embedding model '{MODEL_NAME}'...")
    model = SentenceTransformer(MODEL_NAME)

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(COLLECTION_NAME)

    print(f"\nQuery: {QUERY}")
    if AY_FILTER:
        print(f"Filtering by assessment_year = {AY_FILTER}")

    query_embedding = model.encode([QUERY], convert_to_numpy=True).tolist()

    where_clause = {"assessment_year": AY_FILTER} if AY_FILTER else None

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K,
        where=where_clause,
    )

    print(f"\nTop {TOP_K} results:\n" + "=" * 60)
    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for rank, (cid, doc, meta, dist) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        print(f"\n[{rank}] chunk_id: {cid} | distance: {dist:.4f}")
        print(f"    source: {meta.get('source_file')} | AY: {meta.get('assessment_year')} "
              f"| section: {meta.get('section_id')}")
        print(f"    text preview: {doc[:250]}...")

    print("\n" + "=" * 60)
    print(f"Total chunks in collection: {collection.count()}")


if __name__ == "__main__":
    main()