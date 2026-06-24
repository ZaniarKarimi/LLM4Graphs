#!/usr/bin/env python3
"""
02_extract.py (v4.1)

Extract text from downloaded PDFs.

Key improvements vs. v4.0:
- Optional OCR fallback via ocrmypdf when extracted text is too short (configurable threshold).
- Deterministic output naming: {arxiv_id}.txt
- More explicit logging and per-file error handling.

Notes:
- OCR is optional; if ocrmypdf is not installed, the script will log a warning and proceed
  with the native text layer extraction only.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict

import fitz  # PyMuPDF
from tqdm import tqdm

try:
    import yaml  # type: ignore
except Exception:
    yaml = None


def load_config(path: Path) -> Dict:
    if not path.exists():
        return {}
    if yaml is None:
        raise RuntimeError("PyYAML is required to load config files, but it is not available.")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def setup_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("extract_text")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(str(log_file), mode="w", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def extract_text_pymupdf(pdf_path: Path) -> str:
    text_chunks = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text_chunks.append(page.get_text("text"))
    return "\n".join(text_chunks).strip()


def ocr_pdf(input_pdf: Path, output_pdf: Path, lang: str, logger: logging.Logger) -> bool:
    """
    Runs ocrmypdf to create an OCR'd PDF. Returns True if output exists.
    """
    cmd = [
        "ocrmypdf",
        "--skip-text",
        "--force-ocr",
        "--quiet",
        "--language", lang,
        str(input_pdf),
        str(output_pdf),
    ]
    try:
        subprocess.run(cmd, check=True)
        return output_pdf.exists() and output_pdf.stat().st_size > 0
    except FileNotFoundError:
        logger.warning("ocrmypdf not found on PATH; OCR fallback disabled.")
    except subprocess.CalledProcessError as e:
        logger.error(f"ocrmypdf failed on {input_pdf.name}: {e}")
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config_v4.yaml", help="Path to YAML config.")
    ap.add_argument("--pdf_dir", type=str, default=None, help="Directory containing PDFs.")
    ap.add_argument("--text_dir", type=str, default=None, help="Output directory for text files.")
    ap.add_argument("--min_chars", type=int, default=None, help="OCR fallback threshold (chars).")
    ap.add_argument("--ocr_lang", type=str, default=None, help="OCR language (ocrmypdf).")
    ap.add_argument("--log_file", type=str, default="logs/extract.log", help="Log file path.")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    pdf_dir = Path(args.pdf_dir or cfg.get("data", {}).get("download_dir", "pdfs"))
    text_dir = Path(args.text_dir or cfg.get("data", {}).get("text_dir", "texts"))
    min_chars = int(args.min_chars or cfg.get("extractor", {}).get("use_ocr_when_chars_below", 0) or 0)
    ocr_lang = str(args.ocr_lang or cfg.get("extractor", {}).get("ocr_lang", "eng"))

    logger = setup_logger(Path(args.log_file))

    if not pdf_dir.exists():
        logger.error(f"PDF directory not found: {pdf_dir}")
        return 2

    text_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    logger.info(f"Found {len(pdfs)} PDF files in {pdf_dir}")

    failures = 0

    for pdf_path in tqdm(pdfs, desc="Extracting text"):
        arxiv_id = pdf_path.stem
        out_txt = text_dir / f"{arxiv_id}.txt"
        if out_txt.exists() and out_txt.stat().st_size > 0:
            continue

        try:
            text = extract_text_pymupdf(pdf_path)
            if min_chars > 0 and len(text) < min_chars:
                # OCR fallback
                with tempfile.TemporaryDirectory() as td:
                    ocr_out = Path(td) / f"{arxiv_id}.ocr.pdf"
                    ok = ocr_pdf(pdf_path, ocr_out, ocr_lang, logger)
                    if ok:
                        text2 = extract_text_pymupdf(ocr_out)
                        if len(text2) > len(text):
                            text = text2

            if not text:
                raise ValueError("Empty extracted text")

            out_txt.write_text(text, encoding="utf-8")
        except Exception as e:
            failures += 1
            logger.error(f"Failed to extract text for {pdf_path.name}: {e}")

    logger.info(f"Done. Failed extractions: {failures}/{len(pdfs)}. Texts written to: {text_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
