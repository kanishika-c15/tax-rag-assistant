<!-- <img width="1824" height="900" alt="Animation" src="https://github.com/user-attachments/assets/004e34f2-ce92-4a62-a096-293e5de01887" /> -->
# Indian Tax RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) system for querying the Indian Income Tax Act, Finance Acts, and CBDT Circulars using natural language.

## Overview

This project builds a domain-specific question-answering assistant over Indian tax law documents (Income Tax Act 1961, Finance Acts, CBDT Circulars, and Income Tax Rules) spanning Assessment Years 2019–25. Instead of manually searching through hundreds of pages of legal text, users can ask a question in plain English and receive a grounded, cited answer generated from the most relevant sections of the actual statute.

The system combines structure-aware document chunking, semantic vector search, neural reranking, and LLM-based answer generation into a single pipeline, exposed through an interactive Streamlit interface.

## Key Features

- **Structure-aware legal chunking**: Documents are split by legal section/instruction boundaries (e.g. "Section 80C", "Circular No. 5/2023") rather than fixed-length token windows, preserving legal context within each chunk.
- **Assessment Year (AY) metadata tagging**: Every chunk is tagged with its applicable Assessment Year, inferred from source document paths, enabling year-specific filtering (AY 2019-25) directly in vector search.
- **Two-stage retrieval**: Semantic search (bi-encoder) retrieves a broad candidate set, which is then reranked by a cross-encoder (Cohere Rerank) for higher precision at the top of the results.
- **Grounded answer generation**: An LLM (Llama 3.3 70B via Groq) generates answers strictly from retrieved context, with section-level citations, rather than relying on its own parametric knowledge.
- **Interactive UI**: A Streamlit app with AY filtering, adjustable retrieval/rerank depth, and expandable source-chunk inspection for transparency.

## Architecture

```
Raw PDFs (Income Tax Act, Finance Acts, CBDT Circulars)
        │
        ▼
Structure-aware chunking (chunk_documents.py)
  - Regex-based section/instruction detection
  - AY metadata tagging from file paths
  - Paragraph-level fallback for unstructured documents
        │
        ▼
Deduplication (dedupe_chunks.py)
        │
        ▼
Embedding generation (build_embeddings.py)
  - Sentence-Transformers (all-mpnet-base-v2)
  - Persisted in ChromaDB with metadata (AY, section_id, doc_type)
        │
        ▼
Query pipeline (query_pipeline.py / app.py)
  1. Semantic search  → top-20 candidates (ChromaDB)
  2. Cohere Rerank     → top-5 chunks (rerank-v3.5)
  3. LLM generation    → cited answer (Llama 3.3 70B via Groq)
```

## Tech Stack

| Component | Technology |
|---|---|
| PDF parsing | pdfplumber |
| Chunking | Custom regex-based structure-aware splitter (Python) |
| Embeddings | Sentence-Transformers (`all-mpnet-base-v2`) |
| Vector store | ChromaDB (persistent, local) |
| Reranker | Cohere Rerank (`rerank-v3.5`) |
| LLM | Llama 3.3 70B (via Groq API) |
| UI | Streamlit |

## Project Structure

```
tax-rag-assistant/
├── data/
│   ├── raw/                  # Source PDFs (Finance Acts, IT Act, Rules, Circulars)
│   └── processed/
│       └── chunks.json       # Structure-aware chunked output with metadata
├── db/
│   └── chroma_store/         # Persistent ChromaDB vector store
├── scripts/
│   ├── chunk_documents.py    # PDF → structured chunks with AY tagging
│   ├── fix_ay_tags.py        # Standalone AY-tag correction utility
│   ├── dedupe_chunks.py      # Removes duplicate chunks before embedding
│   ├── build_embeddings.py   # Generates embeddings, populates ChromaDB
│   ├── test_retrieval.py     # Quick semantic-search sanity check
│   ├── query_pipeline.py     # Full CLI pipeline: retrieve → rerank → generate
│   ├── eval_accuracy.py      # Baseline vs. reranked retrieval accuracy comparison
│   └── app.py                # Streamlit UI
├── .env                       # API keys (not committed)
└── README.md
```

## Setup

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd tax-rag-assistant
pip install pdfplumber sentence-transformers chromadb cohere python-dotenv groq streamlit --break-system-packages
```

### 2. Configure API keys

Create a `.env` file in the project root:

```
COHERE_API_KEY=your_cohere_api_key
GROQ_API_KEY=your_groq_api_key
```

- Get a free Cohere key at [dashboard.cohere.com](https://dashboard.cohere.com/welcome/register)
- Get a free Groq key at [console.groq.com](https://console.groq.com)

### 3. Prepare the data

Place source PDFs under `data/raw/` in the following structure:

```
data/raw/
├── finance_acts/
├── income_tax_acts/
├── income_tax_rules/
└── circulars_and_faqs/
```

### 4. Run the pipeline

```bash
# Step 1: Chunk all PDFs into structured, AY-tagged segments
python scripts/chunk_documents.py

# Step 2: Remove duplicate chunks
python scripts/dedupe_chunks.py

# Step 3: Generate embeddings and populate ChromaDB
python scripts/build_embeddings.py

# Step 4 (optional): Sanity-check retrieval
python scripts/test_retrieval.py
```

### 5. Launch the app

```bash
streamlit run scripts/app.py
```

## Evaluation

`eval_accuracy.py` compares retrieval accuracy with and without the Cohere reranking stage on a curated set of section-identification questions, measuring whether the ground-truth section appears at rank #1. This provides a quantifiable, reproducible basis for evaluating the reranker's contribution rather than relying on qualitative impressions alone.

```bash
python scripts/eval_accuracy.py
```

## Known Limitations

- Retrieval accuracy depends on chunk granularity; some cross-referencing provisions (e.g. a section that only imposes a cap defined elsewhere) require the LLM to synthesize across multiple retrieved sections rather than finding a single definitive chunk.
- The Assessment Year tagging is inferred heuristically from file/folder naming conventions and should be spot-checked against source documents for critical use cases.
- This tool is for informational/educational purposes only and is not a substitute for professional tax advice.

## License


This project is for educational and portfolio purposes.  is this good readme file for my project?
