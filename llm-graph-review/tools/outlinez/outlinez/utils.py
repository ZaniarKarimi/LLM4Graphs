import re, math
from typing import List, Optional, Tuple, Dict
import numpy as np
import pandas as pd

DOI_REGEX = re.compile(r'10\.\d{4,9}/[-._;()/:A-Z0-9]+', re.IGNORECASE)

def first_existing(df: pd.DataFrame, names: List[str], default: str = "") -> str:
    for n in names:
        if n in df.columns:
            return n
    df[default] = ""
    return default

def extract_doi(s: str) -> str:
    if not isinstance(s, str):
        return ""
    m = DOI_REGEX.search(s)
    return (m.group(0) if m else "").strip()

def canon_doi(s: str) -> str:
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = str(s).strip()
    if not s:
        return ""
    s = s.replace("https://doi.org/", "").replace("http://doi.org/", "")
    return s.lower()

def norm_title(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip().lower()
    s = re.sub(r'\s+', ' ', s)
    return s

def split_authors(s: str) -> List[str]:
    if not isinstance(s, str):
        return []
    if ';' in s:
        parts = [p.strip() for p in s.split(';') if p.strip()]
    else:
        parts = [p.strip() for p in s.split(',') if p.strip()]
    parts = [re.sub(r'\s+', ' ', p) for p in parts]
    return parts

PREPRINT_DOI_PREFIXES = {
    "10.48550": "arXiv",
    "10.1101": "bioRxiv/medRxiv",
    "10.21203": "ResearchSquare",
    "10.2139": "SSRN",
    "10.31219": "OSF",
    "10.7287": "F1000Research",
    "10.31235": "SocArXiv",
    "10.5195": "PhilSci",
}
PREPRINT_HOSTS = {
    "arxiv.org": "arXiv",
    "biorxiv.org": "bioRxiv",
    "medrxiv.org": "medRxiv",
    "ssrn.com": "SSRN",
    "osf.io": "OSF",
    "researchsquare.com": "ResearchSquare",
    "f1000research.com": "F1000Research",
    "openreview.net": "OpenReview",
}

def detect_preprint(row: pd.Series) -> Tuple[str, str]:
    doi = canon_doi(row.get("doi_can", ""))
    if doi:
        prefix = doi.split('/')[0]
        if prefix in PREPRINT_DOI_PREFIXES:
            return "preprint", f"doi_prefix:{PREPRINT_DOI_PREFIXES[prefix]}"
    for uf in ["URL", "FullTextURL", "RelatedURL", "SourceURL"]:
        val = row.get(uf, "")
        if isinstance(val, str) and val:
            host = re.sub(r'^https?://', '', val.lower()).split('/')[0]
            if host in PREPRINT_HOSTS:
                return "preprint", f"host:{PREPRINT_HOSTS[host]}"
    venue_name = str(row.get("Venue", "") or row.get("Source", "") or "").lower()
    if any(k in venue_name for k in ["arxiv", "biorxiv", "medrxiv", "ssrn", "osf", "research square"]):
        return "preprint", "venue_string_match"
    return "unknown", "none"

def sanitize_years(df: pd.DataFrame, min_year: int=2017, max_year: int=2025) -> pd.DataFrame:
    df = df.copy()
    def coerce_int(x):
        try: return int(float(x))
        except Exception: return np.nan
    if "en_year" in df.columns:
        base_year = pd.Series(df["en_year"]).apply(coerce_int)
        raw_year = df.get("Year", np.nan)
        df["Year_clean"] = base_year.fillna(pd.Series(raw_year).apply(coerce_int))
    else:
        df["Year_clean"] = pd.Series(df.get("Year", np.nan)).apply(coerce_int)
    mask_range = (df["Year_clean"].isna()) | ((df["Year_clean"] >= min_year) & (df["Year_clean"] <= max_year))
    return df.loc[mask_range].copy()

def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["doi_can"] = df["doi_can"].fillna("")
    df["title_norm"] = df["title_norm"].fillna("")
    def keep_best(group: pd.DataFrame) -> pd.Series:
        g = group.assign(__ok=(group["Authors"].astype(str).str.len() > 0) & (group["Title"].astype(str).str.len() > 0))
        cols = [c for c in ["Citations","Cited by","TimesCited"] if c in g.columns]
        if cols:
            g = g.sort_values(by=["__ok", cols[0]], ascending=[False, False])
        else:
            g = g.sort_values(by=["__ok"], ascending=[False])
        return g.iloc[0]
    key = np.where(df["doi_can"] != "", df["doi_can"], df["title_norm"])
    return df.groupby(key, as_index=False, group_keys=False).apply(keep_best).reset_index(drop=True)