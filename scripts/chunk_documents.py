# """
# Structure-aware chunking pipeline for Indian Tax RAG Assistant.

# Run in VS Code (local machine):
#     pip install pdfplumber
#     python chunk_documents.py

# Reads all PDFs under data/raw/ (any nesting depth), detects section-level
# structure (Act sections, Circular numbers), tags each chunk with an
# Assessment Year (AY) inferred from the folder/file path, and writes
# data/processed/chunks.json.

# Falls back to paragraph-level chunking for documents with no detectable
# section structure (e.g. FAQs).
# """

# import os
# import re
# import json
# import pdfplumber

# RAW_DIR = "data/raw"
# OUT_PATH = "data/processed/chunks.json"

# # ---------------------------------------------------------------------------
# # 1. AY tagging from folder/file path
# # ---------------------------------------------------------------------------

# def infer_ay_from_path(path: str) -> str:
#     """
#     Look for a 4-digit year (or 2019-25 style range) anywhere in the path
#     and convert to an Assessment Year string like '2023-24'.
#     Falls back to 'unknown' if nothing is found.
#     """
#     path_lower = path.lower()

#     # Direct AY pattern already in the filename/folder, e.g. AY2023-24
#     ay_match = re.search(r"ay[_\-\s]?(\d{4})[\-_](\d{2,4})", path_lower)
#     if ay_match:
#         start = ay_match.group(1)
#         end = ay_match.group(2)
#         end = end[-2:]
#         return f"{start}-{end}"

#     # Finance Act year -> AY is FY+1 (Finance Act for FY passed in Feb,
#     # applies from April that year, AY is the following year)
#     fy_match = re.search(r"(20\d{2})", path_lower)
#     if fy_match:
#         year = int(fy_match.group(1))
#         return f"{year}-{str(year + 1)[-2:]}"

#     return "unknown"


# def infer_doc_type(path: str) -> str:
#     path_lower = path.lower()
#     if "finance_act" in path_lower or "finance-act" in path_lower:
#         return "finance_act"
#     if "income_tax_act" in path_lower or "income-tax-act" in path_lower:
#         return "income_tax_act"
#     if "income_tax_rules" in path_lower or "income-tax-rules" in path_lower:
#         return "income_tax_rules"
#     if "circular" in path_lower or "faq" in path_lower or "compendium" in path_lower:
#         return "circular_or_faq"
#     return "other"


# # ---------------------------------------------------------------------------
# # 2. PDF text extraction
# # ---------------------------------------------------------------------------

# def extract_text(pdf_path: str) -> str:
#     text_parts = []
#     try:
#         with pdfplumber.open(pdf_path) as pdf:
#             for page in pdf.pages:
#                 page_text = page.extract_text()
#                 if page_text:
#                     text_parts.append(page_text)
#     except Exception as e:
#         print(f"  [WARN] Could not read {pdf_path}: {e}")
#     return "\n".join(text_parts)


# # ---------------------------------------------------------------------------
# # 3. Structure-aware section splitting
# # ---------------------------------------------------------------------------

# # Matches Act section headers like: "80C. Deduction in respect of..."
# # or "10(1). Agricultural income" or "Section 54F."
# SECTION_PATTERN = re.compile(
#     r"(?:^|\n)\s*(?:Section\s+)?(\d{1,3}[A-Z]{0,3}(?:\([0-9A-Za-z]+\))?)\.\s+([A-Z][^\n]{3,120})"
# )

# # Matches Circular headers like: "Circular No. 5/2023" or "CIRCULAR NO. 09/2025"
# CIRCULAR_PATTERN = re.compile(
#     r"(?:^|\n)\s*Circular\s+No\.?\s*([\dA-Za-z/\-]+)",
#     re.IGNORECASE,
# )


# def split_into_sections(text: str, doc_type: str):
#     """
#     Returns list of (section_id, section_title, section_text).
#     Uses Act-section pattern for acts/rules, Circular pattern for circulars,
#     and falls back to paragraph splitting if nothing matches.
#     """
#     pattern = CIRCULAR_PATTERN if doc_type == "circular_or_faq" else SECTION_PATTERN
#     matches = list(pattern.finditer(text))

#     if not matches:
#         return paragraph_fallback(text)

#     sections = []
#     for i, match in enumerate(matches):
#         start = match.start()
#         end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
#         section_id = match.group(1).strip()
#         title = match.group(2).strip() if match.lastindex and match.lastindex >= 2 else ""
#         section_text = text[start:end].strip()

#         # Skip junk: too short to be a real section body
#         if len(section_text) < 40:
#             continue

#         sections.append((section_id, title, section_text))

#     return sections if sections else paragraph_fallback(text)


# def paragraph_fallback(text: str, max_chars: int = 1200):
#     """
#     Fallback for documents with no detectable section structure.
#     Splits on double newlines, then groups paragraphs up to max_chars.
#     """
#     paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 40]
#     chunks = []
#     buffer = ""
#     idx = 1
#     for p in paras:
#         if len(buffer) + len(p) > max_chars and buffer:
#             chunks.append((f"para_{idx}", "", buffer.strip()))
#             idx += 1
#             buffer = ""
#         buffer += ("\n\n" if buffer else "") + p
#     if buffer:
#         chunks.append((f"para_{idx}", "", buffer.strip()))
#     return chunks


# # ---------------------------------------------------------------------------
# # 4. Main pipeline
# # ---------------------------------------------------------------------------

# def main():
#     os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
#     all_chunks = []
#     chunk_counter = 0

#     pdf_paths = []
#     for root, _, files in os.walk(RAW_DIR):
#         for f in files:
#             if f.lower().endswith(".pdf"):
#                 pdf_paths.append(os.path.join(root, f))

#     print(f"Found {len(pdf_paths)} PDFs under {RAW_DIR}")

#     for pdf_path in pdf_paths:
#         print(f"Processing: {pdf_path}")
#         doc_type = infer_doc_type(pdf_path)
#         ay_tag = infer_ay_from_path(pdf_path)

#         text = extract_text(pdf_path)
#         if not text.strip():
#             print(f"  [SKIP] No extractable text.")
#             continue

#         sections = split_into_sections(text, doc_type)
#         print(f"  -> {len(sections)} sections/chunks detected ({'structured' if sections and sections[0][1] else 'paragraph fallback'})")

#         for section_id, title, section_text in sections:
#             chunk_counter += 1
#             all_chunks.append({
#                 "chunk_id": f"chunk_{chunk_counter:05d}",
#                 "source_file": os.path.basename(pdf_path),
#                 "source_path": pdf_path,
#                 "doc_type": doc_type,
#                 "assessment_year": ay_tag,
#                 "section_id": section_id,
#                 "section_title": title,
#                 "text": section_text,
#             })

#     with open(OUT_PATH, "w", encoding="utf-8") as f:
#         json.dump(all_chunks, f, ensure_ascii=False, indent=2)

#     print(f"\nDone. {len(all_chunks)} total chunks written to {OUT_PATH}")


# if __name__ == "__main__":
#     main()

# """
# Structure-aware chunking pipeline for Indian Tax RAG Assistant.

# Run in VS Code (local machine):
#     pip install pdfplumber
#     python chunk_documents.py

# Reads all PDFs under data/raw/ (any nesting depth), detects section-level
# structure (Act sections, Circular numbers), tags each chunk with an
# Assessment Year (AY) inferred from the folder/file path, and writes
# data/processed/chunks.json.

# Falls back to paragraph-level chunking for documents with no detectable
# section structure (e.g. FAQs).
# """

# import os
# import re
# import json
# import pdfplumber

# RAW_DIR = "data/raw"
# OUT_PATH = "data/processed/chunks.json"

# # ---------------------------------------------------------------------------
# # 1. AY tagging from folder/file path
# # ---------------------------------------------------------------------------

# def infer_ay_from_path(path: str) -> str:
#     """
#     Look for a 4-digit year (or 2019-25 style range) anywhere in the path
#     and convert to an Assessment Year string like '2023-24'.
#     Falls back to 'unknown' if nothing is found.
#     """
#     path_lower = path.lower()

#     # Direct AY pattern already in the filename/folder, e.g. AY2023-24
#     ay_match = re.search(r"ay[_\-\s]?(\d{4})[\-_](\d{2,4})", path_lower)
#     if ay_match:
#         start = ay_match.group(1)
#         end = ay_match.group(2)
#         end = end[-2:]
#         return f"{start}-{end}"

#     # Finance Act passed in year X sets rules for FY X-(X+1),
#     # whose Assessment Year is (X+1)-(X+2). E.g. Finance Act 2022
#     # -> FY 2022-23 -> AY 2023-24.
#     fy_match = re.search(r"(20\d{2})", path_lower)
#     if fy_match:
#         year = int(fy_match.group(1))
#         return f"{year + 1}-{str(year + 2)[-2:]}"

#     return "unknown"


# def infer_doc_type(path: str) -> str:
#     path_lower = path.lower()
#     if "finance_act" in path_lower or "finance-act" in path_lower:
#         return "finance_act"
#     if "income_tax_act" in path_lower or "income-tax-act" in path_lower:
#         return "income_tax_act"
#     if "income_tax_rules" in path_lower or "income-tax-rules" in path_lower:
#         return "income_tax_rules"
#     if "circular" in path_lower or "faq" in path_lower or "compendium" in path_lower:
#         return "circular_or_faq"
#     return "other"


# # ---------------------------------------------------------------------------
# # 2. PDF text extraction
# # ---------------------------------------------------------------------------

# def extract_text(pdf_path: str) -> str:
#     text_parts = []
#     try:
#         with pdfplumber.open(pdf_path) as pdf:
#             for page in pdf.pages:
#                 page_text = page.extract_text()
#                 if page_text:
#                     text_parts.append(page_text)
#     except Exception as e:
#         print(f"  [WARN] Could not read {pdf_path}: {e}")
#     return "\n".join(text_parts)


# # ---------------------------------------------------------------------------
# # 3. Structure-aware section splitting
# # ---------------------------------------------------------------------------

# # Matches Act section headers like: "80C. Deduction in respect of..."
# # or "10(1). Agricultural income" or "Section 54F."
# SECTION_PATTERN = re.compile(
#     r"(?:^|\n)\s*(?:Section\s+)?(\d{1,3}[A-Z]{0,3}(?:\([0-9A-Za-z]+\))?)\.\s+([A-Z][^\n]{3,120})"
# )

# # Matches Circular/Instruction headers like: "Circular No. 5/2023",
# # "CIRCULAR NO. 09/2025", "INSTRUCTION No. 1927", "Instruction No. 1745"
# CIRCULAR_PATTERN = re.compile(
#     r"(?:^|\n)\s*(?:Circular|Instruction)\s+No\.?\s*[:\-]?\s*([\dA-Za-z/\-]+)",
#     re.IGNORECASE,
# )


# MAX_SECTION_CHARS = 3000  # if a detected section/instruction is bigger than this,
#                           # split it further so retrieval doesn't return a giant blob


# def split_into_sections(text: str, doc_type: str):
#     """
#     Returns list of (section_id, section_title, section_text).
#     Uses Act-section pattern for acts/rules, Circular/Instruction pattern for
#     circulars, and falls back to paragraph splitting if nothing matches.
#     Any individual detected section that is still very large (e.g. a
#     compendium PDF where regex matched only a few headers across many pages)
#     gets sub-split further so no single chunk balloons into an unrelated blob.
#     """
#     pattern = CIRCULAR_PATTERN if doc_type == "circular_or_faq" else SECTION_PATTERN
#     matches = list(pattern.finditer(text))

#     if not matches:
#         return paragraph_fallback(text)

#     sections = []
#     for i, match in enumerate(matches):
#         start = match.start()
#         end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
#         section_id = match.group(1).strip()
#         title = match.group(2).strip() if match.lastindex and match.lastindex >= 2 else ""
#         section_text = text[start:end].strip()

#         # Skip junk: too short to be a real section body
#         if len(section_text) < 40:
#             continue

#         if len(section_text) <= MAX_SECTION_CHARS:
#             sections.append((section_id, title, section_text))
#         else:
#             # This "section" is too large (likely several instructions/circulars
#             # got merged because the regex missed some headers in between).
#             # Break it into smaller sub-chunks, keeping the original id as prefix.
#             sub_chunks = paragraph_fallback(section_text, max_chars=MAX_SECTION_CHARS)
#             for j, (_, _, sub_text) in enumerate(sub_chunks, start=1):
#                 sub_id = f"{section_id}_part{j}"
#                 sections.append((sub_id, title, sub_text))

#     return sections if sections else paragraph_fallback(text)


# def paragraph_fallback(text: str, max_chars: int = 1200):
#     """
#     Fallback for documents with no detectable section structure.
#     Splits on double newlines, then groups paragraphs up to max_chars.
#     """
#     paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 40]
#     chunks = []
#     buffer = ""
#     idx = 1
#     for p in paras:
#         if len(buffer) + len(p) > max_chars and buffer:
#             chunks.append((f"para_{idx}", "", buffer.strip()))
#             idx += 1
#             buffer = ""
#         buffer += ("\n\n" if buffer else "") + p
#     if buffer:
#         chunks.append((f"para_{idx}", "", buffer.strip()))
#     return chunks


# # ---------------------------------------------------------------------------
# # 4. Main pipeline
# # ---------------------------------------------------------------------------

# def main():
#     os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
#     all_chunks = []
#     chunk_counter = 0

#     pdf_paths = []
#     for root, _, files in os.walk(RAW_DIR):
#         for f in files:
#             if f.lower().endswith(".pdf"):
#                 pdf_paths.append(os.path.join(root, f))

#     print(f"Found {len(pdf_paths)} PDFs under {RAW_DIR}")

#     for pdf_path in pdf_paths:
#         print(f"Processing: {pdf_path}")
#         doc_type = infer_doc_type(pdf_path)
#         ay_tag = infer_ay_from_path(pdf_path)

#         text = extract_text(pdf_path)
#         if not text.strip():
#             print(f"  [SKIP] No extractable text.")
#             continue

#         sections = split_into_sections(text, doc_type)
#         print(f"  -> {len(sections)} sections/chunks detected ({'structured' if sections and sections[0][1] else 'paragraph fallback'})")

#         for section_id, title, section_text in sections:
#             chunk_counter += 1
#             all_chunks.append({
#                 "chunk_id": f"chunk_{chunk_counter:05d}",
#                 "source_file": os.path.basename(pdf_path),
#                 "source_path": pdf_path,
#                 "doc_type": doc_type,
#                 "assessment_year": ay_tag,
#                 "section_id": section_id,
#                 "section_title": title,
#                 "text": section_text,
#             })

#     with open(OUT_PATH, "w", encoding="utf-8") as f:
#         json.dump(all_chunks, f, ensure_ascii=False, indent=2)

#     print(f"\nDone. {len(all_chunks)} total chunks written to {OUT_PATH}")


# if __name__ == "__main__":
#     main()


"""
Structure-aware chunking pipeline for Indian Tax RAG Assistant.

Run in VS Code (local machine):
    pip install pdfplumber
    python chunk_documents.py

Reads all PDFs under data/raw/ (any nesting depth), detects section-level
structure (Act sections, Circular numbers), tags each chunk with an
Assessment Year (AY) inferred from the folder/file path, and writes
data/processed/chunks.json.

Falls back to paragraph-level chunking for documents with no detectable
section structure (e.g. FAQs).
"""

import os
import re
import json
import pdfplumber

RAW_DIR = "data/raw"
OUT_PATH = "data/processed/chunks.json"

# ---------------------------------------------------------------------------
# 1. AY tagging from folder/file path
# ---------------------------------------------------------------------------

def infer_ay_from_path(path: str) -> str:
    """
    Look for a 4-digit year (or 2019-25 style range) anywhere in the path
    and convert to an Assessment Year string like '2023-24'.
    Falls back to 'unknown' if nothing is found.
    """
    path_lower = path.lower()

    # Direct AY pattern already in the filename/folder, e.g. AY2023-24
    ay_match = re.search(r"ay[_\-\s]?(\d{4})[\-_](\d{2,4})", path_lower)
    if ay_match:
        start = ay_match.group(1)
        end = ay_match.group(2)
        end = end[-2:]
        return f"{start}-{end}"

    # Finance Act passed in year X sets rules for FY X-(X+1),
    # whose Assessment Year is (X+1)-(X+2). E.g. Finance Act 2022
    # -> FY 2022-23 -> AY 2023-24.
    fy_match = re.search(r"(20\d{2})", path_lower)
    if fy_match:
        year = int(fy_match.group(1))
        return f"{year + 1}-{str(year + 2)[-2:]}"

    return "unknown"


def infer_doc_type(path: str) -> str:
    path_lower = path.lower()
    if "finance_act" in path_lower or "finance-act" in path_lower:
        return "finance_act"
    if "income_tax_act" in path_lower or "income-tax-act" in path_lower:
        return "income_tax_act"
    if "income_tax_rules" in path_lower or "income-tax-rules" in path_lower:
        return "income_tax_rules"
    if "circular" in path_lower or "faq" in path_lower or "compendium" in path_lower:
        return "circular_or_faq"
    return "other"


# ---------------------------------------------------------------------------
# 2. PDF text extraction
# ---------------------------------------------------------------------------

def extract_text(pdf_path: str) -> str:
    text_parts = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
    except Exception as e:
        print(f"  [WARN] Could not read {pdf_path}: {e}")
    return "\n".join(text_parts)


# ---------------------------------------------------------------------------
# 3. Structure-aware section splitting
# ---------------------------------------------------------------------------

# Matches Act section headers like: "80C. Deduction in respect of..."
# or "10(1). Agricultural income" or "Section 54F."
SECTION_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:Section\s+)?(\d{1,3}[A-Z]{0,3}(?:\([0-9A-Za-z]+\))?)\.\s+([A-Z][^\n]{3,120})"
)

# Matches Circular/Instruction headers like: "Circular No. 5/2023",
# "CIRCULAR NO. 09/2025", "INSTRUCTION No. 1927", "Instruction No. 1745"
CIRCULAR_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:Circular|Instruction)\s+No\.?\s*[:\-]?\s*([\dA-Za-z/\-]+)",
    re.IGNORECASE,
)


# Matches short footnote/amendment-history lines that pdfplumber sometimes
# extracts as if they were standalone numbered "sections", e.g.:
#   "62. Inserted by the IT (Sixth Amdt.) Rules, 2016, w.e.f. 1-4-2016."
#   "78. Substituted by the IT (Fourteenth Amdt.) Rules, 2016, w.e.f. 2-6-2016."
# These carry no substantive legal content (just amendment history) and
# pollute retrieval if kept as separate chunks, so we drop them.
FOOTNOTE_PATTERN = re.compile(
    r"^\s*\d{1,3}[A-Za-z]{0,3}\.\s+"
    r"(Inserted|Substituted|Omitted|Renumbered|Deleted)\b.*?"
    r"(Rules?|Act)\b.*?"
    r"(w\.e\.f\.|w\.r\.e\.f\.|with effect from)",
    re.IGNORECASE | re.DOTALL,
)


def is_footnote_only(text: str) -> bool:
    """
    Returns True if the given text is nothing but a short amendment-history
    footnote (no real rule/section body), so it should not become its own
    chunk in the final dataset.
    """
    stripped = text.strip()
    if len(stripped) > 250:
        # Real section bodies are almost always longer than this;
        # a genuine footnote-only line is short.
        return False
    return bool(FOOTNOTE_PATTERN.match(stripped))


MAX_SECTION_CHARS = 3000  # if a detected section/instruction is bigger than this,
                          # split it further so retrieval doesn't return a giant blob


def split_into_sections(text: str, doc_type: str):
    """
    Returns list of (section_id, section_title, section_text).
    Uses Act-section pattern for acts/rules, Circular/Instruction pattern for
    circulars, and falls back to paragraph splitting if nothing matches.
    Any individual detected section that is still very large (e.g. a
    compendium PDF where regex matched only a few headers across many pages)
    gets sub-split further so no single chunk balloons into an unrelated blob.
    """
    pattern = CIRCULAR_PATTERN if doc_type == "circular_or_faq" else SECTION_PATTERN
    matches = list(pattern.finditer(text))

    if not matches:
        return paragraph_fallback(text)

    sections = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_id = match.group(1).strip()
        title = match.group(2).strip() if match.lastindex and match.lastindex >= 2 else ""
        section_text = text[start:end].strip()

        # Skip junk: too short to be a real section body
        if len(section_text) < 40:
            continue

        # Skip pure amendment-history footnotes (e.g. "62. Inserted by the
        # IT (Sixth Amdt.) Rules, 2016, w.e.f. 1-4-2016.") — no real content.
        if is_footnote_only(section_text):
            continue

        if len(section_text) <= MAX_SECTION_CHARS:
            sections.append((section_id, title, section_text))
        else:
            # This "section" is too large (likely several instructions/circulars
            # got merged because the regex missed some headers in between).
            # Break it into smaller sub-chunks, keeping the original id as prefix.
            sub_chunks = paragraph_fallback(section_text, max_chars=MAX_SECTION_CHARS)
            for j, (_, _, sub_text) in enumerate(sub_chunks, start=1):
                if is_footnote_only(sub_text):
                    continue
                sub_id = f"{section_id}_part{j}"
                sections.append((sub_id, title, sub_text))

    return sections if sections else paragraph_fallback(text)


def paragraph_fallback(text: str, max_chars: int = 1200):
    """
    Fallback for documents with no detectable section structure.
    Splits on double newlines, then groups paragraphs up to max_chars.
    """
    paras = [
        p.strip() for p in text.split("\n\n")
        if len(p.strip()) > 40 and not is_footnote_only(p.strip())
    ]
    chunks = []
    buffer = ""
    idx = 1
    for p in paras:
        if len(buffer) + len(p) > max_chars and buffer:
            chunks.append((f"para_{idx}", "", buffer.strip()))
            idx += 1
            buffer = ""
        buffer += ("\n\n" if buffer else "") + p
    if buffer:
        chunks.append((f"para_{idx}", "", buffer.strip()))
    return chunks


# ---------------------------------------------------------------------------
# 4. Main pipeline
# ---------------------------------------------------------------------------

def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    all_chunks = []
    chunk_counter = 0

    pdf_paths = []
    for root, _, files in os.walk(RAW_DIR):
        for f in files:
            if f.lower().endswith(".pdf"):
                pdf_paths.append(os.path.join(root, f))

    print(f"Found {len(pdf_paths)} PDFs under {RAW_DIR}")

    for pdf_path in pdf_paths:
        print(f"Processing: {pdf_path}")
        doc_type = infer_doc_type(pdf_path)
        ay_tag = infer_ay_from_path(pdf_path)

        text = extract_text(pdf_path)
        if not text.strip():
            print(f"  [SKIP] No extractable text.")
            continue

        sections = split_into_sections(text, doc_type)
        print(f"  -> {len(sections)} sections/chunks detected ({'structured' if sections and sections[0][1] else 'paragraph fallback'})")

        for section_id, title, section_text in sections:
            chunk_counter += 1
            all_chunks.append({
                "chunk_id": f"chunk_{chunk_counter:05d}",
                "source_file": os.path.basename(pdf_path),
                "source_path": pdf_path,
                "doc_type": doc_type,
                "assessment_year": ay_tag,
                "section_id": section_id,
                "section_title": title,
                "text": section_text,
            })

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\nDone. {len(all_chunks)} total chunks written to {OUT_PATH}")


if __name__ == "__main__":
    main()