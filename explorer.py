from src.parser  import parse_filename, extract_pages, build_hierarchy
from src.chunker import chunk_document
from langchain_community.embeddings import HuggingFaceEmbeddings

PDF = 'data/raw_pdfs/apple_2022_10K.pdf'

# ── Load ──────────────────────────────────────────────────────────
company, year = parse_filename(PDF)
print(f"Company: {company}  Year: {year}\n")

pages     = extract_pages(PDF)
hierarchy = build_hierarchy(pages)

print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

chunks       = chunk_document(hierarchy, company, year, embeddings)
text_chunks  = [c for c in chunks if c["type"] == "text"]
table_chunks = [c for c in chunks if c["type"] == "table"]

print(f"\nTotal text chunks  : {len(text_chunks)}")
print(f"Total table chunks : {len(table_chunks)}")


# ── 1. Text chunks ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PARSED TEXT — 10 samples across the document")
print("=" * 60)

step    = max(1, len(text_chunks) // 10)
samples = text_chunks[::step][:10]

for i, c in enumerate(samples):
    print(f"\n[{i+1}]")
    print(f"  Section    : {c['section']}")
    print(f"  Subsection : {c['subsection']}")
    print(f"  Page       : {c['page']}")
    print(f"  Length     : {len(c['text'])} chars")
    print(f"  Text       : {c['text']}")
    print(f"  {'─'*55}")


# ── 2. Financial tables ───────────────────────────────────────────
print("\n" + "=" * 60)
print("FINANCIAL TABLES — top 3 by content richness")
print("=" * 60)

financial_keywords = [
    "Net sales", "Revenue", "Income", "Assets", "Liabilities",
    "Cash", "Earnings", "Total", "Operating", "Gross",
    "sales", "revenue", "income", "assets", "cost", "Cost",
]

financial_tables = [
    c for c in table_chunks
    if (
        20 <= c["page"] <= 60
        and len(c["text"]) > 100
        and any(kw in c["text"] for kw in financial_keywords)
        and any(char.isdigit() for char in c["text"])
    )
]

# Sort by richness — longest summary = most data
financial_tables.sort(key=lambda x: len(x["text"]), reverse=True)

print(f"\nFinancial tables found : {len(financial_tables)} "
      f"out of {len(table_chunks)} total\n")

for i, t in enumerate(financial_tables[:3]):
    print(f"\n{'─'*60}")
    print(f"[Table {i+1}]")
    print(f"  Section  : {t['section']}")
    print(f"  Page     : {t['page']}")
    print(f"  Summary length : {len(t['text'])} chars")

    print(f"\n  WHAT GETS EMBEDDED (AI searches this):")
    for line in t["text"].split("\n"):
        print(f"    {line}")

    print(f"\n  WHAT USER SEES (markdown):")
    md_lines = t["markdown"].split("\n")
    for line in md_lines[:15]:
        print(f"    {line}")
    if len(md_lines) > 15:
        print(f"    ... ({len(md_lines) - 15} more lines)")
    print()