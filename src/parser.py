import re
import pdfplumber
from pathlib import Path


def parse_filename(pdf_path: str) -> tuple[str, str]:
    stem       = Path(pdf_path).stem.lower()
    parts      = re.split(r'[_\-]', stem)
    company    = parts[0] if parts else "unknown"
    year_match = re.search(r'(20\d{2})', stem)
    year       = year_match.group(1) if year_match else "unknown"
    return company, year


def extract_pages(pdf_path: str) -> list[dict]:
    """
    Extract text + tables from every page.
    Uses pdfplumber's native extract_text() which handles
    Apple 10-K layout correctly — no custom column logic needed.
    """
    pages_data = []

    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        print(f"    Total pages : {total}")

        for page_num, page in enumerate(pdf.pages):

            # extract_text with layout=True preserves reading order
            text = page.extract_text(layout=True) or ""

            # Clean up excessive whitespace from layout mode
            lines = []
            for line in text.split("\n"):
                stripped = line.strip()
                if stripped:
                    lines.append(stripped)
            clean_text = "\n".join(lines)

            pages_data.append({
                "page"        : page_num + 1,
                "text"        : clean_text,
                "tables"      : page.extract_tables(),
                "multi_column": False,
            })

    return pages_data


def build_hierarchy(pages_data: list[dict]) -> list[dict]:
    """
    Walk through all pages and label every block with:
    - section    (detected by capitalization + font patterns)
    - subsection
    - page number
    - type: text or table
    """

    def detect_level(line: str):
        line = line.strip()
        if not line or len(line) < 3:
            return None, None

        # Skip lines that are clearly page numbers or noise
        if re.match(r'^\d+$', line):
            return None, None

        # Skip lines that are mostly special characters
        if len(re.findall(r'[a-zA-Z]', line)) < 3:
            return None, None

        # Level 1 — ALL CAPS line, short (main section heading)
        # e.g. "PART I", "ITEM 1. BUSINESS", "RISK FACTORS"
        if (re.match(r'^[A-Z][A-Z\s\d\.\,\-\:]{2,60}$', line)
                and len(line.split()) <= 10
                and len(line) >= 4):
            return 1, line

        # Level 2 — Title Case, multiple words
        # e.g. "Products and Services", "Segment Operating Performance"
        if re.match(r'^[A-Z][a-zA-Z\s\d\.\,\-\:]{4,80}$', line):
            words = line.split()
            if (len(words) >= 2
                    and sum(1 for w in words
                            if w[0].isupper()) >= len(words) * 0.5
                    and len(line) <= 80):
                return 2, line

        return None, None

    doc                = []
    current_section    = "DOCUMENT START"
    current_subsection = None
    current_paragraphs = []
    current_page       = 1

    def flush():
        nonlocal current_paragraphs
        if current_paragraphs:
            doc.append({
                "section"   : current_section,
                "subsection": current_subsection,
                "text"      : " ".join(current_paragraphs),
                "page"      : current_page,
                "type"      : "text",
            })
        current_paragraphs = []

    for page in pages_data:
        current_page = page["page"]

        for line in page["text"].split("\n"):
            line = line.strip()
            if not line:
                continue

            level, heading = detect_level(line)

            if level == 1:
                flush()
                current_section    = heading
                current_subsection = None
            elif level == 2:
                flush()
                current_subsection = heading
            else:
                current_paragraphs.append(line)

        # Attach tables found on this page
        for table in (page["tables"] or []):
            if table:
                doc.append({
                    "section"   : current_section,
                    "subsection": current_subsection,
                    "table"     : table,
                    "page"      : current_page,
                    "type"      : "table",
                })

    flush()
    return doc