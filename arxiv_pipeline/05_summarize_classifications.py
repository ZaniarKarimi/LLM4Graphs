"""Summarize taxonomy classifications produced in llm_analysis/*.json.

Usage:
  python 05_summarize_classifications.py --analysis_zip llm_analysis.zip --out_csv paradigm_distribution_subset.csv

This script is purely for reporting; it does not modify any analysis outputs.
"""

import argparse, zipfile, json
from collections import Counter
import csv

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis_zip", required=True, help="Path to llm_analysis.zip")
    ap.add_argument("--out_csv", required=True, help="Output CSV path")
    args = ap.parse_args()

    counts = Counter()
    total = 0
    with zipfile.ZipFile(args.analysis_zip, "r") as z:
        for name in z.namelist():
            if not (name.startswith("llm_analysis/") and name.endswith(".json")):
                continue
            data = json.loads(z.read(name))
            cls = (data.get("analysis") or {}).get("classification")
            counts[cls] += 1
            total += 1

    # Write CSV
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Classification", "Count", "Share"])
        for cls, c in counts.most_common():
            share = (c / total) if total else 0.0
            w.writerow([cls, c, f"{share:.6f}"])

    print(f"Wrote {args.out_csv} for n={total}")

if __name__ == "__main__":
    main()
