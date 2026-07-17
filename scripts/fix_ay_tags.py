"""
Patches assessment_year field in an already-generated chunks.json,
without re-parsing any PDFs. Fast fix for the AY off-by-one bug.

Run in VS Code (project root):
    python scripts/fix_ay_tags.py
"""

import re
import json

CHUNKS_PATH = "data/processed/chunks.json"


def infer_ay_from_path(path: str) -> str:
    path_lower = path.lower()

    ay_match = re.search(r"ay[_\-\s]?(\d{4})[\-_](\d{2,4})", path_lower)
    if ay_match:
        start = ay_match.group(1)
        end = ay_match.group(2)[-2:]
        return f"{start}-{end}"

    fy_match = re.search(r"(20\d{2})", path_lower)
    if fy_match:
        year = int(fy_match.group(1))
        return f"{year + 1}-{str(year + 2)[-2:]}"

    return "unknown"


def main():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    changed = 0
    for chunk in chunks:
        new_ay = infer_ay_from_path(chunk["source_path"])
        if chunk.get("assessment_year") != new_ay:
            chunk["assessment_year"] = new_ay
            changed += 1

    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"Patched {changed} / {len(chunks)} chunks with corrected AY tags.")


if __name__ == "__main__":
    main()