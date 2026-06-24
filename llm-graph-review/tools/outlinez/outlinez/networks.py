import math
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import networkx as nx
except Exception:
    nx = None

from .utils import first_existing, split_authors

def build_keyword_graph(df, min_count=20, min_pmi=0.0, top_k=100):
    if nx is None:
        raise RuntimeError("networkx is required for keyword graph; please install networkx")
    kw_col = first_existing(df, ["Keywords","Author Keywords","keywords"], default="Keywords")
    kw_lists = []
    for s in df[kw_col].fillna(""):
        lst = [k.strip().lower() for k in str(s).replace("|",";").split(";") if k.strip()]
        kw_lists.append(lst)
    freq = Counter(k for lst in kw_lists for k in lst)
    vocab = {k for k,c in freq.items() if c >= min_count}
    pair_counts = Counter()
    for lst in kw_lists:
        keep = [k for k in lst if k in vocab]
        for i in range(len(keep)):
            for j in range(i+1, len(keep)):
                a,b = sorted((keep[i], keep[j]))
                pair_counts[(a,b)] += 1
    N = max(1, len(kw_lists))
    G = nx.Graph()
    keep_nodes = [k for k,_ in freq.most_common(top_k) if k in vocab]
    for k in keep_nodes:
        G.add_node(k, size=freq[k])
    for (a,b), c_ab in pair_counts.items():
        if a not in G or b not in G: 
            continue
        pmi = math.log((c_ab * N) / (freq[a]*freq[b] + 1e-9))
        if pmi >= min_pmi:
            G.add_edge(a,b, weight=float(pmi))
    return G

def draw_keyword_graph(G, outpath: Path, seed: int=42):
    if nx is None:
        raise RuntimeError("networkx is required for keyword graph; please install networkx")
    pos = nx.spring_layout(G, k=0.3, seed=seed)
    plt.figure(figsize=(10,8))
    sizes = [G.nodes[n].get("size", 10) for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_size=[s for s in sizes], alpha=0.85)
    nx.draw_networkx_edges(G, pos, alpha=0.2)
    label_nodes = sorted(G.nodes(), key=lambda n: G.nodes[n].get("size", 0), reverse=True)[:80]
    labels = {n: n for n in label_nodes}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8)
    plt.axis("off"); plt.tight_layout()
    plt.savefig(outpath, dpi=600); plt.close()

def build_coauthor_graph(df):
    if nx is None:
        raise RuntimeError("networkx is required for coauthor graph; please install networkx")
    G = nx.Graph()
    for authors in df["Authors"].dropna():
        ppl = [a.strip() for a in split_authors(authors) if a.strip()]
        for i in range(len(ppl)):
            for j in range(i+1, len(ppl)):
                u, v = ppl[i], ppl[j]
                if G.has_edge(u,v):
                    G[u][v]["w"] += 1
                else:
                    G.add_edge(u,v, w=1)
    return G

def draw_coauthor_gcc(G, outpath: Path, seed: int=42):
    if nx is None:
        raise RuntimeError("networkx is required for coauthor graph; please install networkx")
    if G.number_of_nodes() == 0:
        plt.figure(figsize=(6,4)); plt.text(0.5,0.5,"No co-authorship data", ha="center")
        plt.axis("off"); plt.savefig(outpath, dpi=300); plt.close(); return
    largest_cc = max(nx.connected_components(G), key=len)
    H = G.subgraph(largest_cc).copy()
    pos = nx.spring_layout(H, k=0.25, seed=seed)
    plt.figure(figsize=(10,8))
    nx.draw_networkx_nodes(H, pos, node_size=20, alpha=0.8)
    nx.draw_networkx_edges(H, pos, alpha=0.15)
    plt.axis("off"); plt.tight_layout()
    plt.savefig(outpath, dpi=600); plt.close()