# Annual Report RAG System

A production-grade RAG (Retrieval-Augmented Generation) pipeline
for querying Apple annual reports (10-K filings).

## Pipeline
1. **Layout-aware parsing** — pdfplumber with column detection
2. **Hierarchical structure** — section → subsection → paragraph tree
3. **Semantic chunking** — split at topic changes using embeddings
4. **Multi-representation tables** — summary + markdown + raw JSON
5. **Rich metadata** — section, page, company, fiscal year per chunk
6. **ChromaDB vector store** — persistent semantic search

## Project Structure
```
Annual_report_rag/
├── data/
│   └── raw_pdfs/          ← add your PDFs here (not tracked)
├── src/
│   ├── parser.py          ← PDF extraction + hierarchy
│   ├── chunker.py         ← semantic chunking + table processing
│   ├── embedder.py        ← ChromaDB storage
│   └── rag.py             ← retrieval + generation
├── db/                    ← ChromaDB (not tracked)
├── main.py                ← run everything
└── requirements.txt
```

## Setup
```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Usage
Add PDFs to `data/raw_pdfs/` named like `apple_2023_10K.pdf` then:
```bash
python main.py
```

## Tech Stack
- `pdfplumber` — PDF parsing
- `sentence-transformers` — embeddings (all-MiniLM-L6-v2)
- `chromadb` — vector store
- `langchain` — chunking utilities