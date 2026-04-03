from src.parser import parse_filename, extract_pages, build_hierarchy

# Test filename parsing
company, year = parse_filename('data/raw_pdfs/apple_2022_10K.pdf')
print(f'Company: {company}  Year: {year}')

# Test PDF extraction on ONE file first
print('\nExtracting pages...')
pages = extract_pages('data/raw_pdfs/apple_2022_10K.pdf')
print(f'Pages extracted: {len(pages)}')
print(f'Multi-column pages: {sum(1 for p in pages if p["multi_column"])}')

# Test hierarchy
print('\nBuilding hierarchy...')
hierarchy = build_hierarchy(pages)
text_nodes  = [n for n in hierarchy if n['type'] == 'text']
table_nodes = [n for n in hierarchy if n['type'] == 'table']
print(f'Text nodes  : {len(text_nodes)}')
print(f'Table nodes : {len(table_nodes)}')

# Show first 5 sections detected
sections = list(dict.fromkeys(n['section'] for n in hierarchy if n['section']))
print(f'\nSections found:')
for s in sections[:5]:
    print(f'  - {s}')

# Show a sample text node
if text_nodes:
    sample = next((n for n in text_nodes if len(n['text']) > 200), text_nodes[0])
    print(f'\nSample node:')
    print(f'  Section : {sample["section"]}')
    print(f'  Page    : {sample["page"]}')
    print(f'  Text    : {sample["text"][:200]}')

print('\nparser.py OK')