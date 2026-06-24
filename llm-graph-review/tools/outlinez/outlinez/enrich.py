from typing import Optional, Dict
import time
import pandas as pd
from .utils import canon_doi, norm_title

try:
    import requests
except Exception:
    requests = None

CROSSREF_BASE = "https://api.crossref.org/works/"
CROSSREF_SEARCH = "https://api.crossref.org/works"
OPENALEX_BASE = "https://api.openalex.org/works"

def crossref_get(doi: str, email: Optional[str]=None, timeout: int=20):
    if requests is None:
        return None
    headers = {"User-Agent": f"OutlineZ/1.0 (mailto:{email})"} if email else {"User-Agent": "OutlineZ/1.0"}
    url = CROSSREF_BASE + requests.utils.quote(doi)
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        if r.status_code == 200:
            return r.json().get("message", {})
    except Exception:
        return None
    return None

def crossref_search_title(title: str, email: Optional[str]=None, timeout: int=20):
    if requests is None:
        return None
    headers = {"User-Agent": f"OutlineZ/1.0 (mailto:{email})"} if email else {"User-Agent": "OutlineZ/1.0"}
    params = {"query.title": title, "rows": 1}
    try:
        r = requests.get(CROSSREF_SEARCH, headers=headers, params=params, timeout=timeout)
        if r.status_code == 200:
            items = r.json().get("message", {}).get("items", [])
            if items:
                return items[0]
    except Exception:
        return None
    return None

def openalex_get_by_doi(doi: str, timeout: int=20):
    if requests is None:
        return None
    url = f"{OPENALEX_BASE}/doi:{requests.utils.quote(doi)}"
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None

def openalex_search_title(title: str, timeout: int=20):
    if requests is None:
        return None
    params = {"search": title, "per_page": 1}
    try:
        r = requests.get(OPENALEX_BASE, params=params, timeout=timeout)
        if r.status_code == 200:
            results = r.json().get("results", [])
            if results:
                return results[0]
    except Exception:
        return None
    return None

def safe_get_year_from_crossref(obj: dict):
    if not obj: return None
    for key in ["published-print", "published-online", "issued"]:
        dd = obj.get(key, {})
        parts = dd.get("date-parts", [])
        if parts and parts[0]:
            try: return int(parts[0][0])
            except Exception: pass
    try:
        return int(obj.get("created", {}).get("date-parts", [[None]])[0][0] or 0) or None
    except Exception:
        return None

def safe_get_container_title_crossref(obj: dict) -> str:
    if not obj: return ""
    ct = obj.get("container-title", [])
    if isinstance(ct, list) and ct:
        return ct[0]
    if isinstance(ct, str):
        return ct
    return ""

def enrich_row(row: pd.Series, email: Optional[str], mode: str, sleep_s: float=0.2) -> Dict[str, Optional[str]]:
    title = str(row.get("Title", "") or row.get("Document Title", "") or row.get("title", "")).strip()
    doi_can = row.get("doi_can", "")
    out = {"en_year": None, "en_venue": None, "en_doi": None, "en_title": None}
    def _sleep():
        try: time.sleep(sleep_s)
        except Exception: pass

    if doi_can:
        cr = crossref_get(doi_can, email=email)
        if cr:
            out["en_doi"] = cr.get("DOI", "").lower()
            out["en_title"] = cr.get("title", [""])[0] if cr.get("title") else ""
            out["en_year"] = safe_get_year_from_crossref(cr)
            out["en_venue"] = safe_get_container_title_crossref(cr)
            return out
        _sleep()
    if title:
        crs = crossref_search_title(title, email=email)
        if crs:
            cr_title = crs.get("title", [""])[0] if crs.get("title") else ""
            if (mode == "exact" and norm_title(cr_title) == norm_title(title)) or (mode == "fuzzy"):
                out["en_doi"] = (crs.get("DOI", "") or "").lower()
                out["en_title"] = cr_title
                out["en_year"] = safe_get_year_from_crossref(crs)
                out["en_venue"] = safe_get_container_title_crossref(crs)
                return out
        _sleep()
    if doi_can:
        oa = openalex_get_by_doi(doi_can)
        if oa:
            out["en_doi"] = (oa.get("doi", "") or "").replace("https://doi.org/", "").lower()
            out["en_title"] = oa.get("title", "")
            y = oa.get("publication_year", None)
            out["en_year"] = int(y) if y else None
            host_venue = oa.get("host_venue", {})
            out["en_venue"] = host_venue.get("display_name", "") if isinstance(host_venue, dict) else ""
            return out
        _sleep()
    if title:
        oa2 = openalex_search_title(title)
        if oa2:
            otitle = oa2.get("title", "")
            if (mode == "exact" and norm_title(otitle) == norm_title(title)) or (mode == "fuzzy"):
                out["en_doi"] = (oa2.get("doi", "") or "").replace("https://doi.org/", "").lower()
                out["en_title"] = otitle
                y = oa2.get("publication_year", None)
                out["en_year"] = int(y) if y else None
                host_venue = oa2.get("host_venue", {})
                out["en_venue"] = host_venue.get("display_name", "") if isinstance(host_venue, dict) else ""
                return out
    return out