"""I/O helpers and schema validators."""
from pathlib import Path
import pandas as pd

REQUIRED_COLS = [
    "title","authors","affiliations","year","venue","venue_type",
    "keywords","abstract","doi_or_arxiv","citations"
]

def load_master_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df

def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
