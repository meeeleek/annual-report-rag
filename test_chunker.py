from src.parser import parse_filename, extract_pages, build_hierarchy
from src.chunker import chunk_document
from langchain_community.embeddings import HuggingFaceEmbeddings

# Reuse parser output
company, year = parse_filename('data/raw_pdfs/apple_2022_10K.pdf')
pages         = extract_pages('data/raw_pdfs/apple_2022_10K.pdf')
hierarchy     = build_hierarchy(pages)

# Load embedding model
print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("Model ready!\n")

# Chunk
print("Chunking...")
chunks = chunk_document(hierarchy, company, year, embeddings)

# Stats
text_chunks  = [c for c in chunks if c["type"] == "text"]
table_chunks = [c for c in chunks if c["type"] == "table"]
sizes        = [c["chunk_index"] for c in text_chunks]
avg_size     = sum(len(c["text"]) for c in text_chunks) // max(len(text_chunks), 1)

print(f"\nResults:")
print(f"  Text chunks  : {len(text_chunks)}")
print(f"  Table chunks : {len(table_chunks)}")
print(f"  Avg text size: {avg_size} chars")

# Show 2 sample text chunks
print(f"\n--- Sample text chunk ---")
sample = next((c for c in text_chunks if len(c["text"]) > 200), text_chunks[0])
print(f"  Section : {sample['section']}")
print(f"  Page    : {sample['page']}")
print(f"  Text    : {sample['text'][:300]}")

# Show 1 sample table chunk
print(f"\n--- Sample table chunk ---")
if table_chunks:
    t = table_chunks[0]
    print(f"  Section  : {t['section']}")
    print(f"  Page     : {t['page']}")
    print(f"  Summary  : {t['text'][:200]}")
    print(f"  Markdown : {t['markdown'][:200]}")

print("\nchunker.py OK")