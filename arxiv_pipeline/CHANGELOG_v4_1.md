# arXiv OA Automation Pipeline — v4.1 (Patch)

This patch is provided to align the automation pipeline **code** with the manuscript's
reproducibility claims and the observed behavior in the attached v4.0 logs.

## What changed (high level)

### 01_download.py
- **Context-aware arXiv ID extraction**: only extracts IDs from explicit arXiv contexts
  (`arxiv.org`, `arXiv:`, `10.48550/arXiv`) to reduce false positives from numeric DOI substrings.
- **Column-name robustness**: handles common variants (`url`/`URL`, `link`/`Link`, etc.).
- Logs both:
  - broad arXiv-like candidates in arXiv context, and
  - strict (year-month bounded) IDs used for download.

### 02_extract.py
- Adds **optional OCR fallback** (via `ocrmypdf`) when extracted text is too short
  (`use_ocr_when_chars_below`, default 800 chars).
- If `ocrmypdf` is not installed, runs in native PyMuPDF mode and logs a warning.

### 03_analyze.py / 04_analyze_vllm.py
- Stronger prompt contract: classification must be one of the four taxonomy labels or `Uncategorized`.
- Robust JSON extraction by **brace matching** (no fragile stop token like `}`).
- Canonical normalization of taxonomy labels.
- When JSON parsing fails, outputs `error = "Parse Error"` and preserves a short raw completion snippet.

### config_v4.yaml
- Updated to match the v4.1 scripts and the manuscript:
  - Colab model: `mistralai/Mistral-7B-Instruct-v0.2`
  - VPS model: `TheBloke/Mistral-7B-Instruct-v0.2-AWQ`
  - OCR threshold: 800 chars (set to 0 to disable)

## Quick run

```bash
python 01_download.py --config config_v4.yaml
python 02_extract.py  --config config_v4.yaml
python 04_analyze_vllm.py --config config_v4.yaml
```

Outputs:
- PDFs: `pdfs/`
- Text: `texts/`
- Analyses: `llm_analysis/`
- Logs: `logs/`
