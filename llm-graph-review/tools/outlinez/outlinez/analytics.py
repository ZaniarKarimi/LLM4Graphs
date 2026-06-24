from typing import Dict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .utils import split_authors, first_existing

def build_publication_trend(df_unique: pd.DataFrame, start: int=2017, end: int=2025) -> pd.DataFrame:
    years = list(range(start, end+1))
    ycol = "Year_clean" if "Year_clean" in df_unique.columns else "Year"
    rows = [{"Year": y, "Publications": int((df_unique[ycol] == y).sum())} for y in years]
    return pd.DataFrame(rows)

def compute_growth_stats(trend: pd.DataFrame) -> Dict[str, float]:
    x = trend["Year"].to_numpy()
    y = trend["Publications"].to_numpy().astype(float)
    mask = (y > 0); x = x[mask]; y = y[mask]
    out = {"R2": None, "p_value": None, "n": int(len(x))}
    if len(x) < 3: return out
    ln_y = np.log(y)
    try:
        from scipy.stats import linregress
        slope, intercept, r, p, _ = linregress(x, ln_y)
        out.update({"R2": float(r*r), "p_value": float(p)})
    except Exception:
        A = np.vstack([x, np.ones_like(x)]).T
        sol, _, _, _ = np.linalg.lstsq(A, ln_y, rcond=None)
        pred = A @ sol
        ssr = float(np.sum((ln_y - pred)**2))
        sst = float(np.sum((ln_y - np.mean(ln_y))**2))
        out["R2"] = 1.0 - (ssr / sst) if sst > 0 else None
        out["p_value"] = None
    return out

def draw_publication_trend(trend: pd.DataFrame, outpath):
    plt.figure(figsize=(7,4.5))
    plt.plot(trend["Year"], trend["Publications"], marker="o")
    plt.xlabel("Year"); plt.ylabel("Publications")
    plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(outpath, dpi=600); plt.close()

def top_authors(df_unique: pd.DataFrame, k: int=10) -> pd.DataFrame:
    from collections import Counter
    cnt = Counter()
    for s in df_unique["Authors"].fillna(""):
        for a in split_authors(s):
            if a: cnt[a] += 1
    rows = [{"Rank": i+1, "Author": a, "Papers": c} for i, (a,c) in enumerate(cnt.most_common(k))]
    return pd.DataFrame(rows)

def top_venues(df_unique: pd.DataFrame, k: int=10) -> pd.DataFrame:
    vcol = "Venue" if "Venue" in df_unique.columns else first_existing(df_unique, ["Source","Journal","PublicationTitle"], default="Venue")
    from collections import Counter
    cnt = Counter([str(v).strip() for v in df_unique[vcol].fillna("") if str(v).strip()])
    rows = [{"Rank": i+1, "Venue": v, "Papers": c} for i, (v,c) in enumerate(cnt.most_common(k))]
    return pd.DataFrame(rows)