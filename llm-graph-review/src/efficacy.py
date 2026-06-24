"""Aggregate curated efficacy snippets into taxonomy summary cells."""
import pandas as pd
from pathlib import Path

def load_curated(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["paradigm","task","metric","value_range","dataset","citation","note"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in curated efficacy CSV: {missing}")
    return df

def summarize_by_paradigm(df: pd.DataFrame) -> dict:
    # returns {Paradigm: "Task1: metric=value_range (dataset) [citation]; ... "}
    out = {}
    for p, g in df.groupby("paradigm"):
        snippets = []
        for _, r in g.iterrows():
            bits = [str(r["task"]).strip()]
            if pd.notna(r["metric"]) and pd.notna(r["value_range"]):
                bits.append(f"{r['metric']}={r['value_range']}")
            if pd.notna(r["dataset"]) and str(r["dataset"]).strip():
                bits.append(f"({r['dataset']})")
            cite = f"[{r['citation']}]" if pd.notna(r["citation"]) and str(r["citation"]).strip() else ""
            note = f" — {r['note']}" if pd.notna(r["note"]) and str(r["note"]).strip() else ""
            snippets.append(" ".join(bits) + f" {cite}{note}".rstrip())
        out[p] = "; ".join(snippets)
    return out
