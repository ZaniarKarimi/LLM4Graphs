#!/usr/bin/env python3
"""
03_analyze.py (v4.1)

Transformers-based analyzer (Colab-friendly) for the arXiv OA pipeline.

Improvements vs. v4.0:
- Stronger prompt constraints and canonical label normalization.
- Robust JSON extraction by brace matching (less brittle than splitting on "{").
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    import yaml  # type: ignore
except Exception:
    yaml = None

from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


def load_config(path: Path) -> Dict:
    if not path.exists():
        return {}
    if yaml is None:
        raise RuntimeError("PyYAML is required to load config files, but it is not available.")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def setup_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("analyze_transformers")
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


def build_prompt(text: str) -> str:
    return (
        "You are an expert reviewer for papers at the intersection of Large Language Models (LLMs) and Graph-Based Learning (GBL).\n"
        "Output ONLY a single JSON object with this schema:\n"
        "{\n"
        '  "classification": one of ["Enhancer","Predictor","Alignment","Knowledge-Augmented","Uncategorized"],\n'
        '  "confidence_score": a number in [0,1],\n'
        '  "key_contributions": an array of 1-5 short strings,\n'
        '  "explanation": 1-4 sentences\n'
        "}\n"
        "No markdown, no extra text.\n\n"
        "=== PAPER EXCERPT ===\n"
        f"{text}\n"
        "=== END EXCERPT ===\n"
    )


def extract_first_json(s: str) -> Optional[str]:
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def repair_json(s: str) -> str:
    s = s.replace("“", '"').replace("”", '"').replace("’", "'")
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def normalize_classification(cls: Any) -> str:
    if cls is None:
        return "Uncategorized"
    t = str(cls).strip().lower()
    if t == "enhancer":
        return "Enhancer"
    if t == "predictor":
        return "Predictor"
    if t == "alignment":
        return "Alignment"
    if t in {"knowledge-augmented", "knowledge augmented", "knowledgeaugmented"}:
        return "Knowledge-Augmented"
    if "knowledge" in t and ("aug" in t or "kg" in t):
        return "Knowledge-Augmented"
    if "graph-rag" in t or "graphrag" in t:
        return "Predictor"
    return "Uncategorized"


def parse_completion(raw: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    js = extract_first_json(raw)
    if js is None:
        return None, "No JSON found"
    js = repair_json(js)
    try:
        obj = json.loads(js)
        obj["classification"] = normalize_classification(obj.get("classification"))
        return obj, None
    except Exception as e:
        return None, str(e)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config_v4.yaml")
    ap.add_argument("--text_dir", type=str, default=None)
    ap.add_argument("--analysis_dir", type=str, default=None)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--truncate_chars", type=int, default=15000)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--log_file", type=str, default="logs/analyze.log")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    text_dir = Path(args.text_dir or cfg.get("data", {}).get("text_dir", "texts"))
    analysis_dir = Path(args.analysis_dir or cfg.get("data", {}).get("analysis_dir", "llm_analysis"))
    model_id = args.model or cfg.get("models", {}).get("colab_model_id") or "mistralai/Mistral-7B-Instruct-v0.2"

    logger = setup_logger(Path(args.log_file))

    if not text_dir.exists():
        logger.error(f"Text directory not found: {text_dir}")
        return 2
    analysis_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(text_dir.glob("*.txt"))
    logger.info(f"Found {len(files)} texts in {text_dir}")
    logger.info(f"Loading model: {model_id}")

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
    gen = pipeline("text-generation", model=model, tokenizer=tok)

    parse_errors = 0
    written = 0

    for f in tqdm(files, desc="Analyzing texts (transformers)"):
        arxiv_id = f.stem
        out_path = analysis_dir / f"{arxiv_id}.json"
        if out_path.exists() and out_path.stat().st_size > 0:
            continue

        txt = f.read_text(encoding="utf-8", errors="ignore")[: args.truncate_chars]
        prompt = build_prompt(txt)

        try:
            out = gen(prompt, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.2, top_p=0.95)[0]["generated_text"]
            parsed, err = parse_completion(out)
            if parsed is None:
                parse_errors += 1
                payload = {"arxiv_id": arxiv_id, "error": "Parse Error", "raw_completion": out[:2000], "analysis": {}}
            else:
                payload = {"arxiv_id": arxiv_id, "analysis": parsed}
            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            written += 1
        except Exception as e:
            parse_errors += 1
            logger.error(f"Failed {arxiv_id}: {e}")

    logger.info(f"Done. Written: {written}/{len(files)}. Parse errors: {parse_errors}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
