# OutlineZ Artifacts (Fixed)

Generates:
- keyword co-occurrence network (PMI)
- co-authorship network (largest CC)
- LDA topics (K=10) + labels + prevalence
- publication trends, growth stats (R², p-value)
- preprint share

## Usage
```bash
python run_pipeline.py   --input updated_Dataset_final-1.csv   --output enriched_master.csv   --artifacts-dir .   --email you@uni.edu   --enrich
```
Use `--no-lda` to skip topics.
