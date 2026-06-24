"""Static network plotting with matplotlib/networkx.
Designed to work without external tools (e.g., Gephi).
By default, no explicit colors are set to comply with neutral styling.
"""
from pathlib import Path
from typing import Optional
import math
import networkx as nx
import matplotlib.pyplot as plt

def _largest_component(G: nx.Graph) -> nx.Graph:
    if G.number_of_nodes() == 0:
        return G
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    return G.subgraph(comps[0]).copy()

def _top_nodes_by_degree(G: nx.Graph, k: int) -> set:
    degs = sorted(G.degree, key=lambda x: x[1], reverse=True)
    keep = set([u for u,_ in degs[:k]])
    return keep

def draw_network_static(G: nx.Graph, outpath: str, layout: str = "spring",
                        limit_nodes: Optional[int] = 400,
                        size_attr: Optional[str] = None,
                        color_attr: Optional[str] = None,
                        seed: int = 42):
    """Render a legible static plot for moderately large graphs.
    - layout: 'spring' | 'kamada_kawai' | 'fr'
    - limit_nodes: if not None, restrict to largest component and top-degree nodes (for readability)
    - size_attr: if provided, node size scales by this attribute (else degree)
    - color_attr: if provided, node colors can be grouped by this attribute (optional; no color is set by default)
    """
    H = _largest_component(G)
    if limit_nodes is not None and H.number_of_nodes() > limit_nodes:
        keep = _top_nodes_by_degree(H, limit_nodes)
        H = H.subgraph(keep).copy()

    # Positions
    if layout == "spring":
        pos = nx.spring_layout(H, seed=seed)
    elif layout == "kamada_kawai":
        pos = nx.kamada_kawai_layout(H)
    else:
        pos = nx.fruchterman_reingold_layout(H, seed=seed)

    # Node sizes
    if size_attr and all(size_attr in H.nodes[n] for n in H.nodes):
        sizes = [max(50.0, float(H.nodes[n][size_attr]) * 50.0) for n in H.nodes]
    else:
        sizes = [max(50.0, float(H.degree(n)) * 10.0) for n in H.nodes]

    # Draw
    fig, ax = plt.subplots(figsize=(10, 8))
    nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.2, width=0.5)
    # By default, do not set explicit colors; matplotlib will use defaults
    nx.draw_networkx_nodes(H, pos, ax=ax, node_size=sizes, alpha=0.9)
    ax.set_axis_off()
    fig.tight_layout()
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return outpath

def draw_network_static_labeled(G: nx.Graph, outpath: str, layout: str = "spring",
                                limit_nodes: int | None = 400, topk_labels: int = 25,
                                seed: int = 42):
    """Like draw_network_static, but labels the top-k degree nodes.
    Overlap avoidance: simple greedy placement with small jitter if too close.
    """
    H = _largest_component(G)
    if limit_nodes is not None and H.number_of_nodes() > limit_nodes:
        keep = _top_nodes_by_degree(H, limit_nodes)
        H = H.subgraph(keep).copy()

    if layout == "spring":
        pos = nx.spring_layout(H, seed=seed)
    elif layout == "kamada_kawai":
        pos = nx.kamada_kawai_layout(H)
    else:
        pos = nx.fruchterman_reingold_layout(H, seed=seed)

    # sizes by degree
    sizes = [max(50.0, float(H.degree(n)) * 10.0) for n in H.nodes]

    # order nodes by degree for labeling
    top_nodes = [u for u,_ in sorted(H.degree, key=lambda x: x[1], reverse=True)[:max(0, topk_labels)]]

    fig, ax = plt.subplots(figsize=(10, 8))
    nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.2, width=0.5)
    nx.draw_networkx_nodes(H, pos, ax=ax, node_size=sizes, alpha=0.9)

    # label placement with simple overlap control
    placed = []
    for n in top_nodes:
        x, y = pos[n]
        # try a few radial offsets to mitigate overlap
        offsets = [(0.0, 0.02), (0.02, 0.02), (-0.02, 0.02), (0.02, -0.02), (-0.02, -0.02), (0.03, 0.0), (-0.03, 0.0)]
        lx, ly = x, y
        for dx, dy in offsets:
            cand = (x+dx, y+dy)
            if all((cand[0]-px)**2 + (cand[1]-py)**2 > 0.002**2 for (px,py) in placed):
                lx, ly = cand
                break
        ax.text(lx, ly, str(n), fontsize=7)
        placed.append((lx, ly))

    ax.set_axis_off()
    fig.tight_layout()
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return outpath


def _overlaps(ax, x, y, text, placed, pad=0.01):
    tmp = ax.text(x, y, text, fontsize=7)
    bb = tmp.get_window_extent(renderer=ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())
    tmp.remove()
    for rect in placed:
        if bb.overlaps(rect):
            return True
    return False

def draw_network_static_labeled_bbox(G: nx.Graph, outpath: str, layout: str = "spring",
                                     limit_nodes: int | None = 400, topk_labels: int = 25,
                                     seed: int = 42):
    H = _largest_component(G)
    if limit_nodes is not None and H.number_of_nodes() > limit_nodes:
        keep = _top_nodes_by_degree(H, limit_nodes)
        H = H.subgraph(keep).copy()

    if layout == "spring":
        pos = nx.spring_layout(H, seed=seed)
    elif layout == "kamada_kawai":
        pos = nx.kamada_kawai_layout(H)
    else:
        pos = nx.fruchterman_reingold_layout(H, seed=seed)

    sizes = [max(50.0, float(H.degree(n)) * 10.0) for n in H.nodes]
    top_nodes = [u for u,_ in sorted(H.degree, key=lambda x: x[1], reverse=True)[:max(0, topk_labels)]]

    fig, ax = plt.subplots(figsize=(10, 8))
    nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.2, width=0.5)
    nx.draw_networkx_nodes(H, pos, ax=ax, node_size=sizes, alpha=0.9)

    placed_bboxes = []
    for n in top_nodes:
        x, y = pos[n]
        # try radial offsets with increasing radius
        tried = False
        for r in [0.0, 0.015, 0.03, 0.045]:
            for dx, dy in [(0,r),(r,0),(-r,0),(0,-r),(r,r),(-r,r),(r,-r),(-r,-r)]:
                tx, ty = x+dx, y+dy
                if not _overlaps(ax, tx, ty, str(n), placed_bboxes):
                    t = ax.text(tx, ty, str(n), fontsize=7)
                    bb = t.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(ax.transData.inverted())
                    placed_bboxes.append(bb)
                    tried = True
                    break
            if tried: break

    ax.set_axis_off()
    fig.tight_layout()
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
    return outpath
