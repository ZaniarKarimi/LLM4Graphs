"""LDA topic modeling utilities (gensim) with coherence and prevalence by year."""
import random
import numpy as np
import pandas as pd
from gensim import corpora, models
from gensim.parsing.preprocessing import preprocess_string
from gensim.models.coherencemodel import CoherenceModel

def _tokenize_series(series):
    return [preprocess_string(str(a)) for a in series.fillna('')]

def train_lda_on_abstracts(df: pd.DataFrame, k: int = 10, seed: int = 42):
    texts = _tokenize_series(df['abstract'])
    dictionary = corpora.Dictionary(texts)
    corpus = [dictionary.doc2bow(t) for t in texts]
    random.seed(seed); np.random.seed(seed)
    lda = models.LdaModel(corpus=corpus, id2word=dictionary, num_topics=k, random_state=seed)
    return lda, dictionary, corpus, texts

def lda_top_words(lda, topn: int = 10) -> pd.DataFrame:
    rows = []
    for t in range(lda.num_topics):
        words = lda.show_topic(t, topn=topn)
        rows.append({
            "topic_id": t,
            "top_terms": ", ".join([w for w,_ in words]),
            "weights": ", ".join([f"{p:.3f}" for _,p in words])
        })
    return pd.DataFrame(rows)

def lda_coherence(lda, texts, dictionary, measure: str = "c_v"):
    cm = CoherenceModel(model=lda, texts=texts, dictionary=dictionary, coherence=measure)
    return cm.get_coherence()

def doc_topic_matrix(lda, corpus, num_topics: int):
    # Returns array shape (n_docs, num_topics) with full distribution
    n = len(corpus)
    mat = np.zeros((n, num_topics), dtype=float)
    for i, bow in enumerate(corpus):
        dist = lda.get_document_topics(bow, minimum_probability=0.0)
        for t, p in dist:
            mat[i, t] = p
    return mat

def topic_prevalence_by_year(df: pd.DataFrame, mat: np.ndarray, year_col: str = "year") -> pd.DataFrame:
    tmp = df[[year_col]].copy()
    for t in range(mat.shape[1]):
        tmp[f"topic_{t}"] = mat[:, t]
    # average prevalence per year
    grouped = tmp.groupby(year_col).mean().reset_index().sort_values(year_col)
    return grouped


def suggest_topic_labels(top_words_df, max_terms: int = 3) -> pd.DataFrame:
    """Heuristic labels from top terms. Returns df(topic_id, label).
    Keep it deterministic and transparent: join top-k terms.
    """
    labels = []
    for _, row in top_words_df.iterrows():
        terms = [t.strip() for t in row['top_terms'].split(',') if t.strip()][:max_terms]
        label = ' / '.join(terms)
        labels.append({'topic_id': int(row['topic_id']), 'label': label})
    return pd.DataFrame(labels)
