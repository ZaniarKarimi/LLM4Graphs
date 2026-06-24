"""
CLI entry point to run the analysis pipeline without notebooks.
Usage examples:
  python -m src.cli ingest-csv path/to/export.csv
  python -m src.cli all
  python -m src.cli trends
  python -m src.cli networks
  python -m src.cli topics
  python -m src.cli taxonomy
  python -m src.cli export
  python -m src.cli ingest-bib path/to/lib.bib
"""
import argparse
from pathlib import Path
import pandas as pd

from .io_utils import load_master_csv, save_csv
from .figs import simple_line
# lazy import inside functions
# from .networks import coauthorship_graph, keyword_graph, add_louvain_communities
# lazy import inside functions
# from .netplot import draw_network_static, draw_network_static_labeled
# lazy import inside functions
# from .topics import train_lda_on_abstracts, lda_top_words, lda_coherence, doc_topic_matrix, topic_prevalence_by_year
from .taxonomy import empty_taxonomy_table
from .efficacy import load_curated, summarize_by_paradigm
from .ingest_bib import bib_to_master_csv
from .ingest_refs import csv_to_master

def _lazy_import_networks():
    try:
        from .networks import coauthorship_graph, keyword_graph, add_louvain_communities
        from .netplot import draw_network_static, draw_network_static_labeled
        return coauthorship_graph, keyword_graph, add_louvain_communities, draw_network_static, draw_network_static_labeled
    except Exception as e:
        raise RuntimeError("Networks pipeline requires networkx and python-louvain. "
                           "Install with: pip install networkx==3.2 python-louvain==0.16") from e

def _lazy_import_topics():
    try:
        from .topics import train_lda_on_abstracts, lda_top_words, lda_coherence, doc_topic_matrix, topic_prevalence_by_year
        return train_lda_on_abstracts, lda_top_words, lda_coherence, doc_topic_matrix, topic_prevalence_by_year
    except Exception as e:
        raise RuntimeError("Topics pipeline requires gensim. "
                           "Install with: pip install gensim==4.3 pyLDAvis==3.4") from e

from .ingest_refs import csv_to_master

def ensure_dirs():
    Path('figures').mkdir(parents=True, exist_ok=True)
    Path('tables').mkdir(parents=True, exist_ok=True)
    Path('data/processed').mkdir(parents=True, exist_ok=True)

def run_trends(df):
    by_year = df.groupby('year').size().reset_index(name='count').sort_values('year')
    by_year.to_csv('tables/publications_by_year.csv', index=False)
    simple_line(by_year['year'], by_year['count'],
                'Annual Publications (2017–2025)', 'Year', '# Publications',
                'figures/trend_by_year.png')

def run_networks(df):
    coauthorship_graph, keyword_graph, add_louvain_communities, draw_network_static, draw_network_static_labeled = _lazy_import_networks()

    import networkx as nx
    G_auth = coauthorship_graph(df)
    add_louvain_communities(G_auth)
    nx.write_gexf(G_auth, 'data/processed/coauthorship_louvain.gexf')
    draw_network_static(G_auth, 'figures/coauthorship_network_static.png', limit_nodes=400)
    draw_network_static_labeled(G_auth, 'figures/coauthorship_network_labeled.png', topk_labels=25)

    G_kw = keyword_graph(df)
    add_louvain_communities(G_kw)
    nx.write_gexf(G_kw, 'data/processed/keyword_graph_louvain.gexf')
    draw_network_static(G_kw, 'figures/keyword_network_static.png', limit_nodes=400)
    draw_network_static_labeled(G_kw, 'figures/keyword_network_labeled.png', topk_labels=25)

def run_topics(df):
    train_lda_on_abstracts, lda_top_words, lda_coherence, doc_topic_matrix, topic_prevalence_by_year = _lazy_import_topics()

    k = 10
    lda, dictionary, corpus, texts = train_lda_on_abstracts(df, k=k, seed=42)
    top_words_df = lda_top_words(lda, topn=10)
    save_csv(top_words_df, Path('tables/lda_topics.csv'))
    cv = lda_coherence(lda, texts, dictionary, measure='c_v')
    with open('tables/lda_coherence.txt','w', encoding='utf-8') as f:
        f.write(f'c_v={cv:.4f}\\n')
    mat = doc_topic_matrix(lda, corpus, num_topics=k)
    prev = topic_prevalence_by_year(df, mat, year_col='year')
    prev.to_csv('tables/topic_prevalence_by_year.csv', index=False)

    # Optional stacked area plot
    import matplotlib.pyplot as plt
    years = prev['year'].values
    vals = prev.drop(columns=['year']).values
    fig, ax = plt.subplots(figsize=(10,5))
    ax.stackplot(years, vals.T, labels=[f'Topic {i}' for i in range(k)])
    ax.set_xlabel('Year'); ax.set_ylabel('Average topic proportion')
    ax.set_title('Topic Prevalence Over Time')
    ax.legend(loc='upper left', ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig('figures/lda_topics_over_time.png', dpi=200)
    plt.close(fig)

def run_taxonomy():
    df = empty_taxonomy_table()
    cur = Path('data/raw/efficacy_curated.csv')
    if cur.exists():
        curated = load_curated(cur)
        summary = summarize_by_paradigm(curated)
        for p, txt in summary.items():
            df.loc[df['Paradigm']==p, 'Reported Efficacy'] = txt
    save_csv(df, Path('tables/taxonomy_summary.csv'))

def run_export():
    import shutil, glob
    release = Path('releases/cli_artifacts')
    release.mkdir(parents=True, exist_ok=True)
    for p in glob.glob('figures/*'):
        shutil.copy(p, release / Path(p).name)
    for p in glob.glob('tables/*.csv'):
        shutil.copy(p, release / Path(p).name)
    shutil.make_archive('releases/llm_graph_review_cli_artifacts', 'zip', release)

def run_venue_breakdown(df):
    share = df['venue_type'].value_counts(normalize=True).rename('fraction')
    counts = df['venue_type'].value_counts().rename('count')
    out = pd.concat([counts, share], axis=1).reset_index().rename(columns={'index':'venue_type'})
    out.to_csv('tables/venue_breakdown.csv', index=False)

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)

    sub.add_parser('all')
    sub.add_parser('trends')
    sub.add_parser('networks')
    sub.add_parser('topics')
    sub.add_parser('taxonomy')
    sub.add_parser('export')
    sub.add_parser('venue')
    p_ing = sub.add_parser('ingest-bib')
    p_csv = sub.add_parser('ingest-csv')
    p_ing.add_argument('bibpath', type=str)
    p_csv.add_argument('csvpath', type=str)
    p_ing.add_argument('--out', type=str, default='data/raw/master_bibliography.csv')
    p_csv.add_argument('--out', type=str, default='data/raw/master_bibliography.csv')

    args = parser.parse_args()
    ensure_dirs()

    if args.cmd == 'ingest-bib':
        bib_to_master_csv(Path(args.bibpath), Path(args.out))
        return
    if args.cmd == 'ingest-csv':
        csv_to_master(Path(args.csvpath), Path(args.out))
        return
        bib_to_master_csv(Path(args.bibpath), Path(args.out))
        return

    df = load_master_csv(Path('data/raw/master_bibliography.csv'))

    if args.cmd in ('trends','all'):
        run_trends(df)
    if args.cmd in ('venue','all'):
        run_venue_breakdown(df)
    if args.cmd in ('networks','all'):
        run_networks(df)
    if args.cmd in ('topics','all'):
        run_topics(df)
    if args.cmd in ('taxonomy','all'):
        run_taxonomy()
    if args.cmd in ('export','all'):
        run_export()

if __name__ == '__main__':
    main()
