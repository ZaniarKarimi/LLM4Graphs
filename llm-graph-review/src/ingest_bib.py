"""
Minimal BibTeX -> master_bibliography.csv converter (no external deps).
Extracts: title, authors, year, venue, venue_type (heuristic), keywords (if present),
abstract (if present), doi_or_arxiv (doi/eprint), citations (blank).
Assumes reasonably standard BibTeX fields.
"""
import re
from pathlib import Path
import pandas as pd

ENTRY_RE = re.compile(r'@(\w+)\s*\{\s*([^,]+)\s*,(.*?)\}\s*', re.DOTALL)

def _parse_fields(body: str) -> dict:
    fields = {}
    # Split by lines but allow commas inside braces by simple state machine
    i = 0; key = None; val = []; depth = 0
    token = ''
    for ch in body:
        token += ch
        if ch == '{': depth += 1
        elif ch == '}': depth = max(0, depth-1)
        elif ch == ',' and depth == 0:
            if '=' in token:
                k, v = token.split('=', 1)
                fields[k.strip().lower()] = v.strip().strip(',').strip()
            token = ''
    if token.strip():
        if '=' in token:
            k, v = token.split('=', 1)
            fields[k.strip().lower()] = v.strip().strip(',').strip()
    # Normalize braces/quotes
    for k,v in list(fields.items()):
        if v.startswith('{') and v.endswith('}'):
            v = v[1:-1]
        if v.startswith('"') and v.endswith('"'):
            v = v[1:-1]
        fields[k] = v.strip()
    return fields

def _authors_list(s: str) -> str:
    # BibTeX 'and'-separated
    parts = [p.strip() for p in s.split(' and ') if p.strip()]
    return ", ".join(parts)

def _venue_type(fields: dict) -> str:
    j = fields.get('journal','').lower()
    bt = fields.get('booktitle','').lower()
    eprint = fields.get('eprint','')
    if 'arxiv' in j or 'arxiv' in bt or fields.get('archiveprefix','').lower() == 'arxiv' or 'arxiv' in eprint.lower():
        return 'preprint'
    if j:
        return 'journal'
    if bt:
        return 'conference'
    return 'unknown'

def bib_to_master_csv(bib_path: Path, out_csv: Path):
    text = bib_path.read_text(encoding='utf-8', errors='ignore')
    rows = []
    for m in ENTRY_RE.finditer(text):
        entry_type, key, body = m.groups()
        fields = _parse_fields(body)
        title = fields.get('title','')
        authors = _authors_list(fields.get('author',''))
        year = fields.get('year','')
        venue = fields.get('journal', fields.get('booktitle',''))
        venue_type = _venue_type(fields)
        keywords = fields.get('keywords', fields.get('keyword',''))
        abstract = fields.get('abstract','')
        doi = fields.get('doi', fields.get('eprint',''))
        rows.append({
            'title': title,
            'authors': authors,
            'affiliations': '',
            'year': year,
            'venue': venue,
            'venue_type': venue_type,
            'keywords': keywords,
            'abstract': abstract,
            'doi_or_arxiv': doi,
            'citations': ''
        })
    df = pd.DataFrame(rows, columns=[
        'title','authors','affiliations','year','venue','venue_type','keywords','abstract','doi_or_arxiv','citations'
    ])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return out_csv
