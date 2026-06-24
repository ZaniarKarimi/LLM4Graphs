# LLM–Graph Review: Reproducibility Package

This repository contains the full pipeline to regenerate **all figures and tables** in the manuscript, plus **minimal demos** for each integration paradigm.

## Quick Start

1. **Create environment**
   ```bash
   conda env create -f environment.yml
   conda activate llm_graph_review
   ```

2. **Place your master bibliography**
   Put your CSV at `data/raw/master_bibliography.csv` with this schema:
   - title, authors, affiliations, year, venue, venue_type, keywords, abstract, doi_or_arxiv, citations

3. **Run notebooks (recommended order)**
   - `notebooks/00_config_and_checks.ipynb`
   - `notebooks/01a_prisma_diagram.ipynb`
   - `notebooks/01b_source_breakdown.ipynb`
   - `notebooks/02a_trends.ipynb`
   - `notebooks/02b_networks.ipynb`
   - `notebooks/02c_authors_affiliations.ipynb`
   - `notebooks/02d_top_cited.ipynb`
   - `notebooks/03a_keywords.ipynb`
   - `notebooks/03b_lda_topics.ipynb`
   - `notebooks/05a_taxonomy_schematics.ipynb`
   - `notebooks/05b_paradigm_compare.ipynb`
   - `notebooks/05c_taxonomy_table.ipynb`
   - `notebooks/06a_future_work.ipynb`
   - `notebooks/07_export_figs_tables.ipynb`
   - `notebooks/08_qc_and_releases.ipynb`

4. **Outputs**
   - `figures/` contains all publication-ready figures (PNG/PDF/SVG).
   - `tables/` contains CSV + TeX tables ready for inclusion.
   - `releases/` contains a zip with all artifacts for submission.

## Demos (toy examples)
- `demos/enhancer_demo.ipynb`
- `demos/predictor_graphrag_demo.ipynb`
- `demos/alignment_demo.ipynb`
- `demos/kg_aug_demo.ipynb`

Each demo is self-contained and runs in a few minutes without external APIs. See `demos/utils.py` for shared helpers.

## Reproducibility Notes
- All notebooks are deterministic with fixed seeds.
- Please keep `data/raw/master_bibliography.csv` **read-only**; processed files will be written to `data/processed/`.
- Exported figures and tables are **auto-named** to match the manuscript (e.g., `figures/trend_by_year.png`).

## Citation
If you use this package, please cite the accompanying paper and this artifact DOI (to be added upon release).


### Curated efficacy snippets (for Table VI)
Add rows to `data/raw/efficacy_curated.csv` with columns:
`paradigm, task, metric, value_range, dataset, citation, note`.
Then run `notebooks/05c_taxonomy_table.ipynb` to inject a concise summary into the **Reported Efficacy** column.


## Command-line pipeline (no notebooks)
Run the full pipeline after placing `data/raw/master_bibliography.csv`:
```bash
python -m src.cli all
```
Or stepwise:
```bash
python -m src.cli trends
python -m src.cli venue
python -m src.cli networks
python -m src.cli topics
python -m src.cli taxonomy
python -m src.cli export
```

## Ingest a BibTeX library to CSV
Convert a `.bib` file to the required CSV format (minimal, regex-based parser):
```bash
python -m src.cli ingest-bib path/to/library.bib --out data/raw/master_bibliography.csv
```
Heuristics:
- `venue_type` is inferred: `preprint` if arXiv is detected, else `journal` if `journal` present, else `conference` if `booktitle` present.
- `authors` are joined by commas from BibTeX `and` separators.
- Missing fields remain blank for manual curation.


## Ingest references from Zotero/EndNote CSV
```bash
python -m src.cli ingest-csv path/to/export.csv --out data/raw/master_bibliography.csv
```

## One-command setup & run (bash)
```bash
./run_all.sh
```
This creates the conda env (if missing), activates it, and runs the full pipeline.


## Quickstart (robust)
### Option A: Conda
```bash
conda env create -f environment.yml
conda activate llm_graph_review
```

### Option B: Pip
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run
Place your bibliography at `data/raw/master_bibliography.csv` (or ingest with `ingest-bib` / `ingest-csv`), then:
```bash
python -m src.cli all
```
(Or stepwise: `trends`, `venue`, `networks`, `topics`, `taxonomy`, `export`)

If a subcommand errors with a missing dependency, install the suggested package and rerun only that subcommand.


## OutlineZ artifacts (merged)

A self-contained pipeline lives under `tools/outlinez/` to generate all figures/tables used in the manuscript:
- Publication trends, growth stats
- Keyword co-occurrence network (PMI)
- Co-authorship GCC
- LDA topics (K=10): top terms + programmatic labels + prevalence

### Quick start
```bash
make outlinez
# outputs into llm-graph-review/figures and llm-graph-review/tables
```
