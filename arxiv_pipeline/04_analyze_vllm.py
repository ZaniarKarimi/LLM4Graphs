#!/usr/bin/env python3
"""
04_analyze_vllm.py (v4.1)

Analyze extracted paper texts with vLLM and produce structured JSON outputs.

Key improvements vs. v4.0:
- Stronger prompt constraints: classification must be one of the taxonomy categories.
- Removes fragile stop=["}"] behavior; instead extracts the first valid JSON object by brace matching.
- Adds canonical normalization for classification labels.
- Records parse errors explicitly and preserves raw completions when parsing fails.

This script is intended for the *arXiv open-access subset* pipeline only.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    import yaml  # type: ignore
except Exception:
    yaml = None

from tqdm import tqdm
from vllm import LLM, SamplingParams


def load_config(path: Path) -> Dict:
    if not path.exists():
        return {}
    if yaml is None:
        raise RuntimeError("PyYAML is required to load config files, but it is not available.")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def setup_logger(log_file: Path) -> logging.Logger:
    logger = logging.getLogger("analyze_vllm")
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
    # Keep prompt stable/deterministic; vLLM will do batching.
    # We explicitly request a single JSON object and forbid extra prose.
    system = (
        "You are an expert reviewer for papers at the intersection of Large Language Models (LLMs) and Graph-Based Learning (GBL). "
        "Your job is to classify the paper into a taxonomy category and extract key contributions."
    )
    instruction = (
        "Read the paper excerpt below and output ONLY a single JSON object with the following schema:\n"
        "{\n"
        '  "classification": one of ["Enhancer","Predictor","Alignment","Knowledge-Augmented","Uncategorized"],\n'
        '  "confidence_score": a number in [0,1],\n'
        '  "key_contributions": an array of 1-5 short bullet-like strings,\n'
        '  "explanation": a short justification (1-4 sentences)\n'
        "}\n"
        "Do not include markdown, code fences, or any text before/after the JSON."
    )
    return f"<s>[INST] {system}\n\n{instruction}\n\n=== PAPER EXCERPT ===\n{text}\n=== END EXCERPT === [/INST]"


def extract_first_json(s: str) -> Optional[str]:
    """
    Extracts the first top-level JSON object by brace matching.
    Returns JSON substring or None.
    """
    if not s:
        return None
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def repair_json(common: str) -> str:
    """
    Minimal repairs for common generation errors:
    - trailing commas before } or ]
    - smart quotes to standard quotes
    """
    s = common.replace("“", '"').replace("”", '"').replace("’", "'")
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def normalize_classification(cls: Any) -> str:
    if cls is None:
        return "Uncategorized"
    t = str(cls).strip().lower()
    # canonical mapping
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
    # common variants
    if "graph-rag" in t or "graphrag" in t:
        return "Predictor"
    if "no category" in t or "none" == t or "unrelated" in t:
        return "Uncategorized"
    return "Uncategorized"


def parse_completion(raw: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Returns (parsed_json, error_message).
    """
    js = extract_first_json(raw)
    if js is None:
        return None, "No JSON object found"
    js2 = repair_json(js)
    try:
        obj = json.loads(js2)
        if isinstance(obj, dict):
            # normalize classification
            obj["classification"] = normalize_classification(obj.get("classification"))
        return obj, None
    except Exception as e:
        return None, f"JSON parse error: {e}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config_v4.yaml", help="Path to YAML config.")
    ap.add_argument("--text_dir", type=str, default=None, help="Directory containing extracted texts.")
    ap.add_argument("--analysis_dir", type=str, default=None, help="Output directory for JSON analyses.")
    ap.add_argument("--model", type=str, default=None, help="vLLM model id (e.g., TheBloke/Mistral-7B-Instruct-v0.2-AWQ).")
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--truncate_chars", type=int, default=15000, help="Chars of prefix full-text to include.")
    ap.add_argument("--log_file", type=str, default="logs/analyze_vllm.log")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    text_dir = Path(args.text_dir or cfg.get("data", {}).get("text_dir", "texts"))
    analysis_dir = Path(args.analysis_dir or cfg.get("data", {}).get("analysis_dir", "llm_analysis"))
    model_id = args.model or cfg.get("models", {}).get("vps_model_id") or "TheBloke/Mistral-7B-Instruct-v0.2-AWQ"

    logger = setup_logger(Path(args.log_file))

    if not text_dir.exists():
        logger.error(f"Text directory not found: {text_dir}")
        return 2

    analysis_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(text_dir.glob("*.txt"))
    logger.info(f"Found {len(files)} text files in {text_dir}")
    logger.info(f"Using model: {model_id}")

    llm = LLM(model=model_id, max_model_len=args.max_model_len)

    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        # No fragile stop sequence; we'll parse JSON by brace matching.
    )

    start = time.time()
    parse_errors = 0
    written = 0

    # vLLM supports batched generation if we send a list of prompts at once.
    # For simplicity and memory safety, we do a small batch size.
    BATCH = 16

    for i in tqdm(range(0, len(files), BATCH), desc="Analyzing papers"):
        batch_files = files[i : i + BATCH]
        prompts = []
        ids = []
        for f in batch_files:
            arxiv_id = f.stem
            ids.append(arxiv_id)
            txt = f.read_text(encoding="utf-8", errors="ignore")
            prompts.append(build_prompt(txt[: args.truncate_chars]))

        outputs = llm.generate(prompts, sampling)

        for arxiv_id, out in zip(ids, outputs):
            out_path = analysis_dir / f"{arxiv_id}.json"
            # keep idempotent behavior
            if out_path.exists() and out_path.stat().st_size > 0:
                continue

            raw = out.outputs[0].text if out.outputs else ""
            parsed, err = parse_completion(raw)

            if parsed is None:
                parse_errors += 1
                payload = {"arxiv_id": arxiv_id, "error": "Parse Error", "raw_completion": raw[:2000], "analysis": {}}
            else:
                payload = {"arxiv_id": arxiv_id, "analysis": parsed}

            out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            written += 1

    elapsed = time.time() - start
    logger.info(f"Done. Written: {written}/{len(files)}. Parse errors: {parse_errors}. Elapsed: {elapsed/60:.2f} min.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
