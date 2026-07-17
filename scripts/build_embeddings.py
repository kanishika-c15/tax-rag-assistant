"""
Generates embeddings for all chunks in data/processed/chunks.json using
Sentence-Transformers (all-mpnet-base-v2) and stores them in a persistent
ChromaDB collection with metadata (assessment_year, doc_type, section_id,
source_file) so that queries can later be filtered by AY / doc type.

Run in VS Code (project root):
    pip install sentence-transformers chromadb --break-system-packages
    python scripts/build_embeddings.py

This is a ONE-TIME (or re-run-when-chunks-change) step. It does not need to
be re-run on every query - ChromaDB persists to disk in db/chroma_store/.
"""

import json
import time

from sentence_transformers import SentenceTransformer
import chromadb

CHUNKS_PATH = "data/processed/chunks.json"
CHROMA_DIR = "db/chroma_store"
COLLECTION_NAME = "tax_rag_chunks"
MODEL_NAME = "all-mpnet-base-v2"
BATCH_SIZE = 64  # encode + upsert in batches to keep memory/time manageable


def load_chunks():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def sanitize_metadata(chunk: dict) -> dict:
    """
    ChromaDB metadata values must be str, int, float or bool (no None,
    no nested objects). Build a clean metadata dict per chunk here.
    """
    return {
        "source_file": str(chunk.get("source_file", "")),
        "doc_type": str(chunk.get("doc_type", "")),
        "assessment_year": str(chunk.get("assessment_year", "unknown")),
        "section_id": str(chunk.get("section_id", "")),
        "section_title": str(chunk.get("section_title", ""))[:300],  # keep it short
    }


def main():
    print("Loading chunks...")
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks.")

    print(f"Loading embedding model '{MODEL_NAME}' (first run downloads it, ~420MB)...")
    model = SentenceTransformer(MODEL_NAME)

    print("Connecting to persistent ChromaDB store...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Fresh collection each full run - delete if it already exists so re-runs
    # don't duplicate/conflict. Comment this out if you want to append instead.
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"Deleted existing collection '{COLLECTION_NAME}' to rebuild fresh.")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # cosine similarity for semantic search
    )

    total = len(chunks)
    start_time = time.time()

    for start in range(0, total, BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        ids = [c["chunk_id"] for c in batch]
        texts = [c["text"] for c in batch]
        metadatas = [sanitize_metadata(c) for c in batch]

        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        done = min(start + BATCH_SIZE, total)
        elapsed = time.time() - start_time
        print(f"  Embedded {done}/{total} chunks... ({elapsed:.1f}s elapsed)")

    print(f"\nDone. {total} chunks embedded and stored in ChromaDB at '{CHROMA_DIR}'.")
    print(f"Collection name: {COLLECTION_NAME}")


if __name__ == "__main__":
    main()