#!/usr/bin/env python3
"""
01_download.py (v4.1)

Download arXiv PDFs for IDs extracted from a metadata CSV.

Key improvements vs. v4.0:
- Context-aware ID extraction to reduce false positives (e.g., numeric substrings in non-arXiv DOIs).
- Robust column-name handling (URL/url, Link/link, DOI/doi, etc.).
- Logs both (i) context-aware broad candidates and (ii) strict (year-month bounded) candidates.
- Deterministic ordering of downloads (sorted IDs) for reproducibility.

This script is designed to be consistent with the manuscript's "artifact alignment" notes:
- The regex is a *format* filter; resolvability and relevance are handled downstream.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

try:
    import yaml  # type: ignore
except Exception:
    yaml = None  # optional

import arxiv
from tqdm import tqdm


# -----------------------
# Regex patterns
# -----------------------

# Broad: any YYYY.NNNN(N) that appears in an arXiv-ish context (arXiv:, arxiv.org, 10.48550/arXiv)
ARXIV_CONTEXT_PAT = re.compile(r"(arxiv\.org|arxiv:|10\.48550\/arxiv)", re.IGNORECASE)

ARXIV_ID_BROAD = re.compile(
    r"""(?ix)
    (?:arxiv:|arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)?
    (\d{4}\.\d{4,5})
    (?:v\d+)?  # optional version suffix
    """
)

# Strict "Diamond Standard" (new-style) with year-month bounds: years 2007-2026 inclusive; month 01-12
ARXIV_ID_STRICT = re.compile(
    r"""(?x)
    (?:arxiv:|arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)?
    ((?:0[7-9]|1[0-9]|2[0-6])(?:0[1-9]|1[0-2])\.\d{4,5})
    (?:v\d+)?  # optional version suffix
    """
)


# -----------------------
# Config / CLI
# -----------------------

def load_config(path: Path) -> Dict:
    if not path.exists():
        return {}
    if yaml is None:
        raise RuntimeError("PyYAML is required to load config files, but it is not available.")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_first_existing(d: Dict, keys: Iterable[str], default: str = "") -> str:
    for k in keys:
        if k in d and pd.notna(d[k]):
            return str(d[k])
    return default


def extract_ids_from_text(text: str, *, strict: bool) -> Set[str]:
    if not text:
        return set()
    if not ARXIV_CONTEXT_PAT.search(text):
        # Do not attempt extraction from non-arXiv contexts to avoid false positives.
        return set()
    pat = ARXIV_ID_STRICT if strict else ARXIV_ID_BROAD
    return {m.group(1) for m in pat.finditer(text)}


def extract_ids_from_row(row: Dict) -> Tuple[Set[str], Set[str]]:
    """
    Returns (broad_ids, strict_ids) extracted from arXiv-ish contexts in the row.
    """
    # Column name variants commonly seen in PoP/GS exports + cleaned snapshots.
    text_fields = [
        # URLs / links
        "url", "URL", "link", "Link",
        "ArticleURL", "FullTextURL", "RelatedURL", "CitationURL", "CitesURL",
        # DOI-like
        "DOI", "doi", "en_doi", "doi_can",
        # sometimes arXiv id is explicit
        "arxiv_id", "arXivId", "ArXivID", "arxiv", "eprint",
    ]

    broad: Set[str] = set()
    strict: Set[str] = set()

    for field in text_fields:
        if field not in row:
            continue
        val = row.get(field, "")
        if val is None:
            continue
        s = str(val)

        # Special case: DOI fields can contain numeric substrings that resemble arXiv IDs.
        # Only extract from DOI when it is explicitly an arXiv DOI.
        if field.lower().startswith("doi") or field.lower() in {"en_doi", "doi_can"}:
            if "10.48550" not in s.lower() and "arxiv" not in s.lower():
                continue

        broad |= extract_ids_from_text(s, strict=False)
        strict |= extract_ids_from_text(s, strict=True)

    return broad, strict


def setup_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("download_arxiv")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(str(log_file), mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def download_one(arxiv_id: str, download_dir: Path, logger: logging.Logger, max_retries: int = 3) -> bool:
    """
    Returns True on success (PDF downloaded), False otherwise.
    """
    pdf_path = download_dir / f"{arxiv_id}.pdf"
    if pdf_path.exists() and pdf_path.stat().st_size > 0:
        return True

    for attempt in range(1, max_retries + 1):
        try:
            search = arxiv.Search(id_list=[arxiv_id])
            paper = next(search.results(), None)
            if paper is None:
                logger.error(f"ArXiv ID not found via API: {arxiv_id}")
                return False

            paper.download_pdf(dirpath=str(download_dir), filename=f"{arxiv_id}.pdf")
            if pdf_path.exists() and pdf_path.stat().st_size > 0:
                return True
            logger.error(f"Downloaded file missing/empty: {arxiv_id}")
        except Exception as e:
            logger.error(f"Failed {arxiv_id} (attempt {attempt}/{max_retries}): {e}")

        time.sleep(2 ** attempt)

    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config_v4.yaml", help="Path to YAML config.")
    ap.add_argument("--input_csv", type=str, default=None, help="Override input CSV path.")
    ap.add_argument("--download_dir", type=str, default=None, help="Override download directory.")
    ap.add_argument("--log_file", type=str, default="logs/download.log", help="Log file path.")
    ap.add_argument("--max_workers", type=int, default=8, help="Thread pool size.")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))

    input_csv = args.input_csv or cfg.get("data", {}).get("input_csv", "enriched_master.csv")
    download_dir = Path(args.download_dir or cfg.get("data", {}).get("download_dir", "pdfs"))
    log_file = Path(args.log_file)

    logger = setup_logger(log_file)

    if not Path(input_csv).exists():
        logger.error(f"Input CSV not found: {input_csv}")
        return 2

    df = pd.read_csv(input_csv)
    logger.info(f"Loaded {len(df):,} rows from {input_csv}")

    broad_all: Set[str] = set()
    strict_all: Set[str] = set()

    for _, row in df.fillna("").iterrows():
        broad, strict = extract_ids_from_row(row.to_dict())
        broad_all |= broad
        strict_all |= strict

    logger.info(f"ArXiv-like candidates in explicit arXiv context (broad): {len(broad_all):,}")
    logger.info(f"Valid arXiv IDs after strict year-month filter: {len(strict_all):,} (Diamond Standard format)")

    # Deterministic ordering for reproducibility
    arxiv_ids = sorted(strict_all)

    download_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Downloading PDFs to: {download_dir.resolve()}")

    successes = 0
    failures: List[str] = []

    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        fut_to_id = {ex.submit(download_one, arxiv_id, download_dir, logger): arxiv_id for arxiv_id in arxiv_ids}
        for fut in tqdm(as_completed(fut_to_id), total=len(fut_to_id), desc="Downloading PDFs"):
            arxiv_id = fut_to_id[fut]
            ok = False
            try:
                ok = bool(fut.result())
            except Exception as e:
                logger.error(f"Unhandled exception for {arxiv_id}: {e}")
                ok = False

            if ok:
                successes += 1
            else:
                failures.append(arxiv_id)

    logger.info(f"Downloaded PDFs: {successes:,}/{len(arxiv_ids):,}")
    if failures:
        logger.info(f"Failed IDs ({len(failures)}): {', '.join(failures[:50])}{' ...' if len(failures)>50 else ''}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
