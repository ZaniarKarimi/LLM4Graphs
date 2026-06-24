# Code and Data Bundle

**Companion code and data for:** Large Language Models Meet Graph-Based Learning: A Systematic Review and Bibliometric Analysis

**Authors:** Zaniar Karimi, Sadegh Sulaimany, Hashem Parvin

**Repository:** https://github.com/ZaniarKarimi/LLM4Graphs

---

## Contents

```
code_and_data_bundle/
├── llm-graph-review/              Bibliometric analysis Python package
│   ├── src/                       13 Python modules
│   │   ├── authors.py             Author-name parsing and disambiguation
│   │   ├── clean.py               Keyword normalization, title canonicalization
│   │   ├── cli.py                 Command-line interface
│   │   ├── efficacy.py            Efficacy-curve computation
│   │   ├── figs.py                Plotting helpers
│   │   ├── ingest_bib.py          Bibliography ingestion (RIS, BibTeX, CSV)
│   │   ├── ingest_refs.py         Reference-list ingestion
│   │   ├── io_utils.py            CSV/JSON I/O helpers
│   │   ├── netplot.py             Static network plotting (matplotlib/networkx)
│   │   ├── networks.py            Co-authorship and keyword co-occurrence construction
│   │   ├── tables.py              Table-generation helpers
│   │   ├── taxonomy.py            Four-paradigm taxonomy classification
│   │   └── topics.py              LDA topic modeling helpers
│   ├── notebooks/                 17 Jupyter notebooks (00_config through 08_qc_and_releases)
│   ├── demos/                     4 paradigm demonstration notebooks
│   │   ├── enhancer_demo.ipynb
│   │   ├── predictor_graphrag_demo.ipynb
│   │   ├── alignment_demo.ipynb
│   │   └── kg_aug_demo.ipynb
│   ├── tools/outlinez/            Companion network-enrichment tool
│   ├── data/raw/                  Input CSV schema and curated data
│   ├── Makefile                   Build targets
│   ├── run_all.sh                 One-shot reproduction driver
│   ├── requirements.txt           pip dependencies
│   └── environment.yml            Conda environment
│
├── arxiv_pipeline/                arXiv full-text automation pipeline (v4.2)
│   ├── 01_download.py             Context-aware arXiv ID extraction and PDF download
│   ├── 02_extract.py              PyMuPDF text extraction with optional OCR fallback
│   ├── 03_analyze.py              Transformers-based LLM analysis (Colab T4)
│   ├── 04_analyze_vllm.py         vLLM-based analysis (RTX 3090, the 682-paper run)
│   ├── 05_summarize_classifications.py  Taxonomy-label aggregation
│   ├── config_v4.yaml             Run configuration
│   └── CHANGELOG_v4_1.md          Version history
│
├── analysis_outputs/              Frozen outputs of the v4.2 pipeline run
│   ├── logs/                      8 log files
│   │   ├── download.log
│   │   ├── download_resume.log
│   │   ├── extract.log
│   │   ├── analyze.log
│   │   ├── analyze_resume.log
│   │   ├── analyze_final.log
│   │   ├── analyze_vllm.log
│   │   └── analyze_vllm_final.log  (the definitive 682-paper run, 92 KB)
│   ├── llm_analysis/              682 per-paper JSON classification outputs
│   └── texts/                     682 extracted full-text files
│
├── tables/                        10 generated CSV tables
│   ├── table_publication_trends.csv
│   ├── table_publication_trends_2017_2025.csv
│   ├── table_publication_trends_cumulative.csv
│   ├── table_top_authors.csv
│   ├── table_top_keywords.csv
│   ├── table_top_venues.csv
│   ├── table_topics_top_terms.csv
│   ├── table_topic_prevalence_by_year.csv
│   ├── table_per_year_venue_type_counts.csv
│   └── table_venue_type_distribution.csv
│
├── datasets/                      Authoritative datasets
│   ├── corpus.csv                 1,978 rows; 1,893 in 2018 to Feb 2025 window
│   ├── enriched_master.csv        1,869 rows; alternative enrichments
│   ├── publication_trends_2018_2025.csv   Author-provided summary
│   ├── top10_authors_2017_2025.csv        Author-provided summary
│   ├── paradigm_distribution_2017_2025.csv  Author-provided summary
│   ├── updated_Dataset_with_keywords.csv  1,978 rows; no Paradigm column
│   └── full_corpus_classification.csv      Rule-based paradigm labels for all 1,893 papers
│
├── manuscript/                    Latest manuscript
│   ├── main.tex                   LaTeX source
│   ├── main.pdf                   Compiled PDF (20 pages)
│   └── figures/                   11 PNG + 8 SVG figure files
│
├── figure_scripts/                Figure regeneration scripts
│   ├── classify_full_corpus.py    Rule-based paradigm classifier (all 1,893 papers)
│   ├── regenerate_figures.py  Regenerates figures 4, 5, 6
│   ├── regenerate_paradigm.py Regenerates Figure 6
│   └── regenerate_prisma.py    Regenerates Figure 1
│
├── README.md                      This file
└── .gitignore
```

---

## Quick Start

### A) Reproduce bibliometric figures and tables

```bash
cd llm-graph-review/
pip install -r requirements.txt
# Place your master bibliography at data/raw/master_bibliography.csv
# (see data/raw/README.txt for the required column schema)
./run_all.sh
# Outputs: figures/*.png, tables/*.csv
```

### B) Reproduce arXiv automation run

```bash
cd arxiv_pipeline/
pip install vllm pymupdf ocrmypdf
python 01_download.py --config config_v4.yaml    # ~683 PDFs
python 02_extract.py --config config_v4.yaml     # ~682 text files
python 04_analyze_vllm.py --config config_v4.yaml  # 682 JSON analyses, ~9m30s on RTX 3090
python 05_summarize_classifications.py           # paradigm distribution table
# Diff your outputs against ../analysis_outputs/ to verify reproducibility
```

### C) Recompile the manuscript

```bash
cd manuscript/
tectonic -X compile main.tex
# Produces main.pdf (20 pages, IEEEtran)
```

### D) Regenerate figures

```bash
cd figure_scripts/
pip install matplotlib networkx pandas numpy
python3 classify_full_corpus.py     # full-corpus paradigm classification
python3 regenerate_figures.py   # figures 4, 5, 6
python3 regenerate_prisma.py     # figure 1
```

---

## Dataset Selection

Six candidate datasets were provided during the review process. `corpus.csv` was selected as the definitive dataset based on three criteria:

| Dataset | Rows | Has Paradigm | Has Keywords | Year-sum (2018 to Feb 2025) |
|---|---|---|---|---|
| enriched_master.csv | 1,869 | No | Yes | 1,869 |
| updated_Dataset.csv | 1,978 | No | No | 1,853 |
| updated_Dataset_with_keywords.csv | 1,978 | No | Yes | 1,893 |
| updated_Dataset_final.csv | 1,978 | Yes (different labels) | Yes | 1,893 |
| updated_Dataset_final-1.csv | 1,978 | Yes | Yes | 1,893 |
| **corpus.csv** | **1,978** | **Yes** | **Yes** | **1,893** |

`corpus.csv` is byte-identical to `updated_Dataset_final-1.csv` and matches both author-provided summary CSVs exactly. Every quantitative claim in the manuscript is grounded in this file.

---

## Pipeline Run Summary

The frozen logs in `analysis_outputs/logs/` document the v4.2 arXiv pipeline run cited in the manuscript:

| Stage | Count |
|---|---|
| Candidate IDs passing strict arXiv format regex | 687 |
| PDFs successfully downloaded | 683 |
| Text files successfully extracted (PyMuPDF) | 682 |
| LLM analysis outputs written (.json) | 682 |
| JSON parse errors | 3 |
| vLLM analysis wall-clock time | 9m30s |
| Estimated token speed (input / output) | 2,573 / 341 toks/s |

---

## What This Bundle Excludes

| Item | Reason |
|---|---|
| mistral_local/ (tokenizer and config) | Redistribute via HuggingFace: mistralai/Mistral-7B-Instruct-v0.2, TheBloke/Mistral-7B-Instruct-v0.2-AWQ |
| Mistral-7B model weights (~14 GB) | Same as above; never bundled |
| master_bibliography.csv (full) | User-supplied; not redistributed (dynamic source indexes). The schema is documented at llm-graph-review/data/raw/README.txt |

---

## Cross-Validation Status

All manuscript claims have been verified against the code and log files:

- Model identifiers match code (mistralai/Mistral-7B-Instruct-v0.2 in 03_analyze.py; AWQ variant in 04_analyze_vllm.py)
- Library dependencies match code (PyMuPDF and ocrmypdf in 02_extract.py; vLLM in 04_analyze_vllm.py)
- Pipeline statistics match logs (687 to 683 to 682, 9m30s, 2573/341 toks/s)
- All 24 references verified accurate (arXiv IDs, venue names, years, page numbers)
- All statistics in the manuscript match corpus.csv

---

## Contact

- **Zaniar Karimi** — zaniar.karimi@uok.ac.ir
- **Sadegh Sulaimany** — s.sulaimany@uok.ac.ir
- **Hashem Parvin** — h.parvin@uok.ac.ir

SBNA Labs, Faculty of Engineering, University of Kurdistan, Sanandaj, Kurdistan, Iran

---

MIT License. See the repository at https://github.com/ZaniarKarimi/LLM4Graphs for details.
