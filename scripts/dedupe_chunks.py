"""
Removes duplicate chunks (identical text content, appearing due to duplicate
raw PDFs) from chunks.json. This must be run BEFORE re-running
build_embeddings.py, so that duplicate near-identical chunks don't crowd out
genuinely different content in the top-K retrieval results.

Run in VS Code (project root):
    python scripts/dedupe_chunks.py

Produces:
    data/processed/chunks.json  (overwritten - a backup of the original
                                  is saved as chunks_before_dedupe.json)
"""

import json
import shutil
import os

CHUNKS_PATH = "data/processed/chunks.json"
BACKUP_PATH = "data/processed/chunks_before_dedupe.json"


def normalize(text: str) -> str:
    """Collapse whitespace so near-identical formatting doesn't block dedup."""
    return " ".join(text.split()).strip().lower()


def main():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Loaded {len(chunks)} chunks.")

    # Back up the original before overwriting, just in case.
    if not os.path.exists(BACKUP_PATH):
        shutil.copyfile(CHUNKS_PATH, BACKUP_PATH)
        print(f"Backed up original to {BACKUP_PATH}")

    seen_texts = set()
    deduped = []
    duplicate_count = 0

    for chunk in chunks:
        key = normalize(chunk["text"])
        if key in seen_texts:
            duplicate_count += 1
            continue
        seen_texts.add(key)
        deduped.append(chunk)

    print(f"Removed {duplicate_count} duplicate chunks.")
    print(f"Remaining unique chunks: {len(deduped)}")

    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(deduped, f, ensure_ascii=False, indent=2)

    print(f"\nSaved deduplicated chunks to {CHUNKS_PATH}")
    print("Next step: re-run 'python scripts/build_embeddings.py' to rebuild "
          "the ChromaDB collection with the deduplicated chunks.")


if __name__ == "__main__":
    main()