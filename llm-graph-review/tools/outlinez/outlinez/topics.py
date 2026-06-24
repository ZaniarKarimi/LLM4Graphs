from typing import List, Dict
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

def build_corpus(df: pd.DataFrame, text_cols: List[str]) -> List[str]:
    texts = []
    for _, r in df.iterrows():
        parts = []
        for c in text_cols:
            val = str(r.get(c, "") or "").strip()
            if val: parts.append(val)
        texts.append(" ".join(parts))
    return texts

def lda_topics(df: pd.DataFrame, text_cols: List[str], K: int=10, random_state: int=42,
               max_df: float=0.95, min_df: int=5, max_features: int=50000):
    docs = build_corpus(df, text_cols)
    vect = CountVectorizer(stop_words='english',
                           token_pattern=r"(?u)\b[A-Za-z][A-Za-z\-]{2,}\b",
                           max_df=max_df, min_df=min_df,
                           max_features=max_features)
    X = vect.fit_transform(docs)
    lda = LatentDirichletAllocation(n_components=K, random_state=random_state,
                                    learning_method='batch', max_iter=20)
    W = lda.fit_transform(X)   # doc-topic
    H = lda.components_        # topic-term
    vocab = np.array(vect.get_feature_names_out())
    return lda, W, H, vocab

def top_terms_per_topic(H, vocab, topn=12) -> Dict[int, List[Dict[str, float]]]:
    out = {}
    for k in range(H.shape[0]):
        row = H[k]
        idx = np.argsort(row)[::-1][:topn]
        terms = [{"term": vocab[i], "weight": float(row[i])} for i in idx]
        out[k] = terms
    return out

def programmatic_label(terms: List[Dict[str, float]], max_words: int=3) -> str:
    words = [t["term"] for t in terms[:max_words]]
    return "-".join(words)

def topic_prevalence_by_year(W: np.ndarray, years: np.ndarray, start: int, end: int) -> pd.DataFrame:
    K = W.shape[1]
    rows = []
    for y in range(start, end+1):
        mask = (years == y)
        if mask.sum() == 0:
            rows.append([y] + [0.0]*K)
        else:
            mean = W[mask].mean(axis=0)
            rows.append([y] + list(mean))
    cols = ["Year"] + [f"T{k+1}" for k in range(K)]
    return pd.DataFrame(rows, columns=cols)

def draw_topic_prevalence_area(df_prev: pd.DataFrame, outpath):
    plt.figure(figsize=(9,5))
    x = df_prev["Year"].to_numpy()
    ys = df_prev.drop(columns=["Year"]).to_numpy().T
    plt.stackplot(x, ys)
    plt.xlabel("Year"); plt.ylabel("Mean topic proportion")
    plt.tight_layout(); plt.savefig(outpath, dpi=600); plt.close()