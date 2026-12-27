"""
Computes precision, recall, F1 (macro-averaged, since both MedQA and
PubMedQA are multi-class problems) alongside accuracy, from the saved
per-question CSVs in results/.

Usage:
    python compute_metrics.py
"""
import csv
from pathlib import Path
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

RESULTS_DIR = Path("./results")


def load_predictions(csv_path):
    gold, pred_kg, pred_baseline = [], [], []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gold.append(row["gold"])
            pred_kg.append(row["pred_kg"])
            pred_baseline.append(row["pred_baseline"])
    return gold, pred_kg, pred_baseline


def report(name, gold, preds):
    acc = accuracy_score(gold, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold, preds, average="macro", zero_division=0
    )
    print(f"{name}:")
    print(f"  Accuracy:  {acc:.2%}")
    print(f"  Precision: {precision:.2%}  (macro-avg)")
    print(f"  Recall:    {recall:.2%}  (macro-avg)")
    print(f"  F1 Score:  {f1:.2%}  (macro-avg)")
    print()
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def main():
    all_results = {}
    for dataset_name, filename in [("MedQA", "medqa_results.csv"), ("PubMedQA", "pubmedqa_results.csv")]:
        path = RESULTS_DIR / filename
        if not path.exists():
            print(f"  {filename} not found, skipping {dataset_name}.")
            continue

        gold, pred_kg, pred_baseline = load_predictions(path)
        print(f"=== {dataset_name} (n={len(gold)}) ===\n")
        all_results[f"{dataset_name}_KG-RAG"] = report("KG-RAG", gold, pred_kg)
        all_results[f"{dataset_name}_Baseline"] = report("Baseline (no KG)", gold, pred_baseline)

    return all_results


if __name__ == "__main__":
    main()