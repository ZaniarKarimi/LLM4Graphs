"""Author name disambiguation and affiliation mapping (heuristic placeholders)."""
import pandas as pd

def split_authors(authors_str: str) -> list[str]:
    if not isinstance(authors_str, str):
        return []
    parts = [p.strip() for p in authors_str.replace(';',',').split(',') if p.strip()]
    return parts

def top_authors(df: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        for a in split_authors(row['authors']):
            rows.append({"author": a, "venue": row['venue'], "year": row['year']})
    adf = pd.DataFrame(rows)
    top = adf['author'].value_counts().head(k).reset_index()
    top.columns = ['author','count']
    return top
