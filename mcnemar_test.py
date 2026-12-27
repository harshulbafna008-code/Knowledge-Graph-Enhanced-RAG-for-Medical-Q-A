"""
Runs McNemar's test to check whether the difference between KG-RAG and
baseline is statistically significant, or could plausibly be due to chance.

McNemar's test is the right test here because we have PAIRED predictions --
the same questions answered by both systems -- rather than independent
samples.

Usage:
    python mcnemar_test.py
"""
import csv
from pathlib import Path
from statsmodels.stats.contingency_tables import mcnemar
import numpy as np

RESULTS_DIR = Path("./results")


def load_correctness(csv_path):
    kg_correct, baseline_correct = [], []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            kg_correct.append(int(row["kg_correct"]))
            baseline_correct.append(int(row["baseline_correct"]))
    return kg_correct, baseline_correct


def run_mcnemar(name, kg_correct, baseline_correct):
    a = sum(1 for k, b in zip(kg_correct, baseline_correct) if k == 1 and b == 1)
    b = sum(1 for k, b in zip(kg_correct, baseline_correct) if k == 1 and b == 0)
    c = sum(1 for k, b in zip(kg_correct, baseline_correct) if k == 0 and b == 1)
    d = sum(1 for k, b in zip(kg_correct, baseline_correct) if k == 0 and b == 0)

    table = [[a, b], [c, d]]
    use_exact = (b + c) < 25
    result = mcnemar(table, exact=use_exact, correction=not use_exact)

    print(f"\n{name}")
    print(f"  Both correct: {a} | KG-RAG only correct: {b} | Baseline only correct: {c} | Both wrong: {d}")
    print(f"  McNemar statistic: {result.statistic:.4f}")
    print(f"  p-value: {result.pvalue:.4f}")
    if result.pvalue < 0.05:
        print(f"  -> Statistically significant difference (p < 0.05)")
    else:
        print(f"  -> NOT statistically significant (p >= 0.05) -- "
              f"the observed difference could plausibly be due to chance at this sample size.")


def main():
    for dataset_name, filename in [("MedQA", "medqa_results.csv"), ("PubMedQA", "pubmedqa_results.csv")]:
        path = RESULTS_DIR / filename
        if not path.exists():
            print(f"{filename} not found, skipping {dataset_name}.")
            continue
        kg_correct, baseline_correct = load_correctness(path)
        run_mcnemar(f"{dataset_name} (n={len(kg_correct)}): KG-RAG vs Baseline", kg_correct, baseline_correct)


if __name__ == "__main__":
    main()