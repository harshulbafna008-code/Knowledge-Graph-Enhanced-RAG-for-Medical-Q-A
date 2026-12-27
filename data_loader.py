"""
Loads MedQA (USMLE) and PubMedQA from HuggingFace datasets.

Usage:
    from data_loader import load_medqa, load_pubmedqa
"""
from datasets import load_dataset


def load_medqa():
    """
    MedQA-USMLE: 4-option multiple choice questions from US medical licensing exams.
    ~12,723 questions, train/val/test split 10,178/1,272/1,273.
    """
    ds = load_dataset("GBaker/MedQA-USMLE-4-options")
    return ds


def load_pubmedqa():
    """
    PubMedQA: yes/no/maybe questions grounded in PubMed abstracts.
    1,000 labeled (pqa_labeled) + 61,297 unlabeled (pqa_unlabeled).
    """
    labeled = load_dataset("qiaojin/PubMedQA", "pqa_labeled")
    unlabeled = load_dataset("qiaojin/PubMedQA", "pqa_unlabeled")
    return labeled, unlabeled


def preview(ds, n=2):
    for i, item in enumerate(ds):
        if i >= n:
            break
        print(item)
        print("---")


if __name__ == "__main__":
    print("Loading MedQA...")
    medqa = load_medqa()
    print(medqa)
    preview(medqa["test"])

    print("\nLoading PubMedQA...")
    pubmedqa_labeled, pubmedqa_unlabeled = load_pubmedqa()
    print(pubmedqa_labeled)
    preview(pubmedqa_labeled["train"])
