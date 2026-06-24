"""
Flexible CSV → master_bibliography.csv ingester for Zotero/EndNote-like exports.
Tries multiple column name variants; leaves blanks if unavailable.
"""
from pathlib import Path
import pandas as pd

# Possible column name variants per field (lowercased, stripped)
CANDIDATES = {
    "title": ["title"],
    "authors": ["author", "authors", "creator", "contributors"],
    "year": ["year", "date", "publication year"],
    "venue": ["publication title", "journal", "source", "journal name", "book title", "booktitle"],
    "venue_type": ["item type", "type"],
    "keywords": ["keywords", "keyword", "tags"],
    "abstract": ["abstract", "abstract note"],
    "doi_or_arxiv": ["doi", "url", "eprint", "arxiv id", "arxivid"],
    "affiliations": [],
    "citations": ["times cited", "citation count"]
}

def _first_present(row: pd.Series, keys: list[str]) -> str:
    for k in keys:
        if k in row and pd.notna(row[k]) and str(row[k]).strip():
            return str(row[k]).strip()
    return ""

def _normalize_authors(s: str) -> str:
    # Zotero may use "Last, First; Last, First"; EndNote may use "Last, First|Last, First"
    if not s:
        return ""
    sep = ';' if ';' in s else ('|' if '|' in s else ' and ')
    parts = [p.strip() for p in s.split(sep) if p.strip()]
    return ", ".join(parts)

def _infer_venue_type(s: str) -> str:
    s = (s or "").lower()
    if "preprint" in s or "arxiv" in s:
        return "preprint"
    if "journal" in s or "article" in s:
        return "journal"
    if "conference" in s or "proceedings" in s or "inproceedings" in s:
        return "conference"
    return ""

def csv_to_master(csv_path: Path, out_csv: Path) -> Path:
    df = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in df.columns}
    def lc(row): return {k.lower().strip(): v for k, v in row.items()}

    rows = []
    for _, r in df.iterrows():
        rr = lc(r)
        title = _first_present(rr, CANDIDATES["title"])
        authors = _normalize_authors(_first_present(rr, CANDIDATES["authors"]))
        year = _first_present(rr, CANDIDATES["year"])
        venue = _first_present(rr, CANDIDATES["venue"])
        venue_type = _first_present(rr, CANDIDATES["venue_type"]) or _infer_venue_type(venue)
        keywords = _first_present(rr, CANDIDATES["keywords"])
        abstract = _first_present(rr, CANDIDATES["abstract"])
        doi_or_arxiv = _first_present(rr, CANDIDATES["doi_or_arxiv"])
        citations = _first_present(rr, CANDIDATES["citations"])
        rows.append({
            "title": title,
            "authors": authors,
            "affiliations": "",
            "year": year,
            "venue": venue,
            "venue_type": venue_type,
            "keywords": keywords,
            "abstract": abstract,
            "doi_or_arxiv": doi_or_arxiv,
            "citations": citations
        })
    out = pd.DataFrame(rows, columns=[
        "title","authors","affiliations","year","venue","venue_type","keywords","abstract","doi_or_arxiv","citations"
    ])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out_csv
