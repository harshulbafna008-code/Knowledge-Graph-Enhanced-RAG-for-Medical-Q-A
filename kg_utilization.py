"""
Measures what fraction of questions actually retrieved any relevant KG facts
at all, per dataset -- this directly tests the "domain mismatch" hypothesis
(that PubMedQA's broader topics fall outside the KG's clinical scope more
often than MedQA's do). No LLM calls needed, so this is fast.

Usage:
    python kg_utilization.py
"""
import csv
from pathlib import Path
from retriever import HybridRetriever
from vector_store import load_vectorstore

RESULTS_DIR = Path("./results")


def load_questions(csv_path):
    with open(csv_path, encoding="utf-8") as f:
        return [row["question"] for row in csv.DictReader(f)]


def analyze(name, questions, retriever):
    fact_counts = []
    zero_fact_count = 0
    for q in questions:
        result = retriever.retrieve(q)
        n_facts = len(result["kg_facts"])
        fact_counts.append(n_facts)
        if n_facts == 0:
            zero_fact_count += 1

    avg_facts = sum(fact_counts) / len(fact_counts) if fact_counts else 0
    pct_with_facts = 100 * (len(questions) - zero_fact_count) / len(questions) if questions else 0

    print(f"\n{name} (n={len(questions)})")
    print(f"  Questions with >=1 KG fact retrieved: {len(questions) - zero_fact_count}/{len(questions)} "
          f"({pct_with_facts:.1f}%)")
    print(f"  Average KG facts retrieved per question: {avg_facts:.1f}")
    print(f"  Questions with ZERO KG facts: {zero_fact_count}")


def main():
    retriever = HybridRetriever(vectorstore=None, nodes_csv="primekg_full/nodes.csv",
                                 relations_csv="primekg_full/relations.csv")

    for dataset_name, filename in [("MedQA", "medqa_results.csv"), ("PubMedQA", "pubmedqa_results.csv")]:
        path = RESULTS_DIR / filename
        if not path.exists():
            print(f"{filename} not found, skipping {dataset_name}.")
            continue
        questions = load_questions(path)
        analyze(dataset_name, questions, retriever)


if __name__ == "__main__":
    main()