"""Cleaning: deduplication, normalization, type casting."""
import re
import pandas as pd

def normalize_keywords(s: str) -> list[str]:
    if not isinstance(s, str):
        return []
    tokens = [w.strip().lower() for w in re.split(r'[;,]\s*', s) if w.strip()]
    # simple harmonization examples
    norm = []
    for t in tokens:
        if t in {"llm","llms","large language model","large language models"}:
            t = "large language models"
        norm.append(t)
    return norm

def coerce_year(x):
    try:
        y = int(x)
        if 2000 <= y <= 2100:
            return y
    except Exception:
        pass
    return None
