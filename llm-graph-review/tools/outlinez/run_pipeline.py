#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np

from outlinez.utils import first_existing, extract_doi, canon_doi, norm_title, sanitize_years, deduplicate, detect_preprint
from outlinez.enrich import enrich_row
from outlinez.analytics import build_publication_trend, compute_growth_stats, draw_publication_trend, top_authors, top_venues
from outlinez.networks import build_keyword_graph, draw_keyword_graph, build_coauthor_graph, draw_coauthor_gcc
from outlinez.topics import lda_topics, top_terms_per_topic, programmatic_label, topic_prevalence_by_year, draw_topic_prevalence_area

def main():
    ap = argparse.ArgumentParser(description="OutlineZ fixed artifacts pipeline")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--artifacts-dir", default=".")
    ap.add_argument("--email", default=None)
    ap.add_argument("--match-mode", choices=["exact","fuzzy"], default="exact")
    ap.add_argument("--enrich", action="store_true")
    ap.add_argument("--min-year", type=int, default=2017)
    ap.add_argument("--max-year", type=int, default=2025)
    ap.add_argument("--min-kw-count", type=int, default=20)
    ap.add_argument("--kw-topk", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-lda", action="store_true", help="Skip topic modeling")
    args = ap.parse_args()

    art = Path(args.artifacts_dir)
    figs = art / "figures"; figs.mkdir(parents=True, exist_ok=True)
    tbls = art / "tables"; tbls.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, dtype=str, keep_default_na=False, na_values=["","NaN","nan"])
    title_col = first_existing(df, ["Title","Document Title","title"], default="Title")
    authors_col = first_existing(df, ["Authors","authors","Author Names"], default="Authors")
    year_col = first_existing(df, ["Year","year"], default="Year")
    doi_col = first_existing(df, ["DOI","doi","DOI/URL","Identifier","doi_or_arxiv"], default="DOI")
    venue_col = first_existing(df, ["Venue","Source","Journal","PublicationTitle"], default="Venue")
    url_col = first_existing(df, ["URL","FullTextURL","RelatedURL","SourceURL"], default="URL")
    kw_col = first_existing(df, ["Keywords","Author Keywords","keywords"], default="Keywords")
    abs_col = first_existing(df, ["Abstract","abstract"], default="Abstract")

    for c in [title_col, authors_col, year_col, doi_col, venue_col, url_col, kw_col, abs_col]:
        if c not in df.columns:
            df[c] = ""

    df["doi_can"] = df[doi_col].apply(lambda x: canon_doi(extract_doi(x) or x))
    df["title_norm"] = df[title_col].apply(norm_title)
    df["Title"] = df[title_col]; df["Authors"] = df[authors_col]
    df["Year"] = df[year_col]; df["Venue"] = df[venue_col]
    df["URL"] = df[url_col]; df["Keywords"] = df[kw_col]; df["Abstract"] = df[abs_col]

    if args.enrich:
        enriched = []
        for idx, row in df.iterrows():
            info = enrich_row(row, email=args.email, mode=args.match_mode)
            enriched.append(info)
            if (idx+1) % 50 == 0:
                print(f"Enriched {idx+1}/{len(df)} rows...")
        en_df = pd.DataFrame(enriched)
        for c in ["en_year","en_venue","en_doi","en_title"]:
            df[c] = en_df.get(c, None)
        df["doi_can"] = np.where(df["en_doi"].fillna("") != "", df["en_doi"].fillna("").map(canon_doi), df["doi_can"])
        if args.match_mode == "exact":
            df["Title"] = np.where(df["en_title"].fillna("").str.len() > 0, df["en_title"], df["Title"])
        else:
            df["Title"] = np.where(df["en_title"].fillna("").str.len() > 0, df["en_title"], df["Title"])
        df["Venue"] = np.where(df["en_venue"].fillna("").str.len() > 0, df["en_venue"], df["Venue"])

    # Years + preprints + dedup
    df = sanitize_years(df, min_year=args.min_year, max_year=args.max_year)
    vtype = []; vsrc = []
    for _, r in df.iterrows():
        t, s = detect_preprint(r); vtype.append(t); vsrc.append(s)
    df["venue_type"] = vtype; df["venue_type_source"] = vsrc
    df_unique = deduplicate(df)
    df_unique.to_csv(args.output, index=False)

    # Trends
    trend = build_publication_trend(df_unique, start=args.min_year, end=args.max_year)
    trend.to_csv(tbls / f"table_publication_trends_{args.min_year}_{args.max_year}.csv", index=False)
    draw_publication_trend(trend, figs / f"fig_publication_trend_{args.min_year}_{args.max_year}.png")
    gstats = compute_growth_stats(trend)

    # Preprint
    pp = int((df_unique["venue_type"].str.lower() == "preprint").sum())
    tot = int(len(df_unique))
    preprint_share = round(100.0 * pp / tot, 2) if tot > 0 else float("nan")
    pd.DataFrame([{"total": tot, "preprint_count": pp, "preprint_percent": preprint_share}]).to_csv(tbls / "table_preprint_share.csv", index=False)

    # Top authors/venues
    ta = top_authors(df_unique, k=10); tv = top_venues(df_unique, k=10)
    ta.to_csv(tbls / "table_top_authors.csv", index=False)
    tv.to_csv(tbls / "table_top_venues.csv", index=False)

    # Keyword network
    try:
        from numpy.random import seed as npseed
        npseed(args.seed)
        G_kw = build_keyword_graph(df_unique, min_count=args.min_kw_count, min_pmi=0.0, top_k=args.kw_topk)
        draw_keyword_graph(G_kw, figs / "fig_keyword_cooccurrence_network.png", seed=args.seed)
    except Exception as e:
        print(f"Keyword graph skipped: {e}")

    # Co-authorship
    try:
        G_ca = build_coauthor_graph(df_unique)
        draw_coauthor_gcc(G_ca, figs / "fig_coauthorship_network.png", seed=args.seed)
    except Exception as e:
        print(f"Co-authorship graph skipped: {e}")

    # LDA Topics
    if not args.no_lda:
        try:
            K = 10
            lda, W, H, vocab = lda_topics(df_unique, ["Title","Abstract"], K=K, random_state=args.seed)
            top_terms = top_terms_per_topic(H, vocab, topn=12)
            # Export topics top terms
            rows = []
            for k in range(K):
                tid = f"T{k+1}"
                for rank, td in enumerate(top_terms[k], start=1):
                    rows.append({"TopicID": tid, "Rank": rank, "Term": td["term"], "Weight": td["weight"]})
            pd.DataFrame(rows).to_csv(tbls / "topics_top_terms.csv", index=False)
            # Programmatic labels
            topics_json = []
            for k in range(K):
                tid = f"T{k+1}"
                label = programmatic_label(top_terms[k], max_words=3)
                topics_json.append({"id": tid, "label": label, "top_terms": [t["term"] for t in top_terms[k]]})
            (Path(args.artifacts_dir) / "topics_labels.json").write_text(json.dumps({"topics": topics_json}, indent=2), encoding="utf-8")
            # Prevalence by year
            years = df_unique.get("Year_clean", df_unique.get("Year")).astype('float').fillna(-1).astype(int).to_numpy()
            prev = topic_prevalence_by_year(W, years, args.min_year, args.max_year)
            prev.to_csv(tbls / "topics_prevalence_by_year.csv", index=False)
            draw_topic_prevalence_area(prev, figs / "fig_topic_prevalence_area.png")
        except Exception as e:
            print(f"LDA topics skipped: {e}")

    # stats.json
    stats = {
        "total_unique": tot,
        "preprint_count": pp,
        "preprint_percent": preprint_share,
        "growth": {
            "model": "log-linear ln(Pubs) ~ Year",
            "R2": gstats.get("R2"),
            "p_value": gstats.get("p_value"),
            "n_points": gstats.get("n"),
            "years": [int(y) for y in trend["Year"].tolist()],
            "counts": [int(c) for c in trend["Publications"].tolist()]
        }
    }
    (Path(args.artifacts_dir) / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[OK] Completed.")

if __name__ == "__main__":
    main()
