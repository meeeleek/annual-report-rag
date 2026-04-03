import re
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import HuggingFaceEmbeddings


def clean_text(text: str) -> str:
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def table_to_markdown(table: list) -> str:
    if not table:
        return ""
    header_row = 0
    for i, row in enumerate(table):
        non_empty = [c for c in row if c and str(c).strip()]
        if len(non_empty) >= 2:
            header_row = i
            break
    rows = []
    for i, row in enumerate(table):
        clean = [str(c).strip() if c else "" for c in row]
        if not any(clean):
            continue
        rows.append("| " + " | ".join(clean) + " |")
        if i == header_row:
            rows.append("| " + " | ".join(["---"] * len(clean)) + " |")
    return "\n".join(rows)


def table_to_summary(table: list, section: str, page: int) -> str:
    if not table or len(table) < 2:
        return ""
    cleaned = []
    for row in table:
        cleaned.append([str(c).strip() if c else "" for c in row])
    header_row_idx = 0
    for i, row in enumerate(cleaned):
        if sum(1 for c in row if c) >= 2:
            header_row_idx = i
            break
    headers   = cleaned[header_row_idx]
    data_rows = cleaned[header_row_idx + 1:]
    data_rows = [r for r in data_rows if any(c for c in r)]
    if not data_rows:
        return ""
    non_empty_headers = [h for h in headers if h]
    lines = [f"Table from '{section}' on page {page}."]
    if non_empty_headers:
        lines.append(f"Columns: {', '.join(non_empty_headers)}.")
    for row in data_rows[:10]:
        label = next((c for c in row if c), None)
        if not label:
            continue
        values = []
        for h, v in zip(headers[1:], row[1:]):
            if v and v != label:
                if h:
                    values.append(f"{h}: {v}")
                else:
                    values.append(v)
        if values:
            lines.append(f"{label}: {' | '.join(values)}")
        else:
            lines.append(label)
    if len(data_rows) > 10:
        lines.append(f"... and {len(data_rows) - 10} more rows.")
    return "\n".join(lines)


def chunk_document(
    hierarchy   : list[dict],
    company     : str,
    fiscal_year : str,
    embeddings  = None,
) -> list[dict]:

    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    semantic_splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type  = "percentile",
        breakpoint_threshold_amount= 85,
    )
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size   = 800,
        chunk_overlap= 100,
    )

    chunks      = []
    text_count  = 0
    table_count = 0

    for node in hierarchy:

        # ── Text ─────────────────────────────────────────────
        if node["type"] == "text":
            text = clean_text(node["text"])

            # Skip short noise
            if len(text) < 80:
                continue

            # Skip page footer artifacts "2022 Form 10-K | 35"
            if re.match(
                r'^\|?\s*\d{4}\s+Form\s+10-[KQ]\s*\|?\s*\d*\s*$',
                text
            ):
                continue

            # Skip exhibit noise — chunks with 3+ SEC form references
            legal_refs = len(re.findall(r'\b(8-K|10-K|10-Q|S-3)\b', text))
            if legal_refs >= 3:
                continue

            sub_texts = (
                recursive_splitter.split_text(text)
                if len(text) > 6000
                else [text]
            )

            for sub in sub_texts:
                try:
                    splits = semantic_splitter.split_text(sub)
                except Exception:
                    splits = recursive_splitter.split_text(sub)

                for i, chunk in enumerate(splits):
                    if len(chunk.strip()) < 50:
                        continue
                    chunks.append({
                        "text"       : chunk,
                        "section"    : node["section"]    or "Unknown",
                        "subsection" : node["subsection"] or "Unknown",
                        "page"       : node["page"],
                        "type"       : "text",
                        "company"    : company,
                        "fiscal_year": fiscal_year,
                        "chunk_index": i,
                    })
                    text_count += 1

        # ── Table ────────────────────────────────────────────
        elif node["type"] == "table":
            raw      = node.get("table", [])
            section  = node["section"] or "Unknown"
            summary  = table_to_summary(raw, section, node["page"])
            markdown = table_to_markdown(raw)

            if not summary or len(summary) < 50:
                continue

            # Check for real financial signals
            has_dollar      = "$" in summary
            has_percentage  = bool(re.search(r'\d+\.\d+%', summary))
            has_real_numbers= bool(
                re.search(r'\b\d{2,}\b', summary)
            ) and has_dollar

            # Skip TOC/index tables — statement names + page refs, no $ amounts
            is_toc = (
                not has_dollar
                and "Consolidated Statements" in summary
                and any(str(n) in summary for n in range(28, 60))
            )
            if is_toc:
                continue

            # Skip tables with no real financial content at all
            if not has_real_numbers and not has_percentage:
                continue

            chunks.append({
                "text"       : summary,
                "markdown"   : markdown,
                "raw"        : json.dumps(raw),
                "section"    : section,
                "subsection" : node["subsection"] or "Unknown",
                "page"       : node["page"],
                "type"       : "table",
                "company"    : company,
                "fiscal_year": fiscal_year,
                "chunk_index": 0,
            })
            table_count += 1

    print(f"    Text chunks  : {text_count}")
    print(f"    Table chunks : {table_count}")
    print(f"    Total        : {len(chunks)}")
    return chunks