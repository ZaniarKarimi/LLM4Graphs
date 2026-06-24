"""Co-authorship and keyword co-occurrence graphs with Louvain communities."""
import itertools
import networkx as nx
import pandas as pd
from .authors import split_authors
from .clean import normalize_keywords
try:
    from community import community_louvain
except Exception:
    community_louvain = None

def coauthorship_graph(df: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    for _, row in df.iterrows():
        authors = split_authors(row['authors'])
        for a in authors:
            G.add_node(a)
        for u, v in itertools.combinations(set(authors), 2):
            if G.has_edge(u, v):
                G[u][v]['w'] += 1
            else:
                G.add_edge(u, v, w=1)
    return G

def keyword_graph(df: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    for _, row in df.iterrows():
        kws = normalize_keywords(row.get('keywords',''))
        for k in kws:
            G.add_node(k)
        for u, v in itertools.combinations(sorted(set(kws)), 2):
            if G.has_edge(u, v):
                G[u][v]['w'] += 1
            else:
                G.add_edge(u, v, w=1)
    return G

def add_louvain_communities(G: nx.Graph) -> dict:
    if community_louvain is None:
        raise ImportError("python-louvain not installed")
    part = community_louvain.best_partition(G)  # node -> community id
    nx.set_node_attributes(G, part, name="community")
    return part
