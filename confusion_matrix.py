"""
Prints a confusion matrix for each dataset/system, so you can see exactly
which answer classes are being confused with which.

Usage:
    python confusion_matrix.py
"""
import csv
from pathlib import Path
from sklearn.metrics import confusion_matrix
import numpy as np

RESULTS_DIR = Path("./results")


def load_predictions(csv_path):
    gold, pred_kg, pred_baseline = [], [], []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gold.append(row["gold"])
            pred_kg.append(row["pred_kg"])
            pred_baseline.append(row["pred_baseline"])
    return gold, pred_kg, pred_baseline


def print_confusion(name, gold, preds):
    labels = sorted(set(gold) | set(preds))
    cm = confusion_matrix(gold, preds, labels=labels)

    print(f"\n{name} -- Confusion Matrix (rows = actual, columns = predicted)")
    header = "        " + "".join(f"{l:>8}" for l in labels)
    print(header)
    for i, row_label in enumerate(labels):
        row_str = "".join(f"{v:>8}" for v in cm[i])
        print(f"{row_label:>8}{row_str}")


def main():
    for dataset_name, filename in [("MedQA", "medqa_results.csv"), ("PubMedQA", "pubmedqa_results.csv")]:
        path = RESULTS_DIR / filename
        if not path.exists():
            print(f"{filename} not found, skipping {dataset_name}.")
            continue

        gold, pred_kg, pred_baseline = load_predictions(path)
        print(f"\n{'='*50}\n{dataset_name} (n={len(gold)})\n{'='*50}")
        print_confusion("KG-RAG", gold, pred_kg)
        print_confusion("Baseline (no KG)", gold, pred_baseline)


if __name__ == "__main__":
    main()