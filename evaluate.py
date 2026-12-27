"""
Runs KG-RAG and the no-KG baseline across sampled MedQA + PubMedQA test questions.
Saves results incrementally to a CSV after every question, so a rate-limit crash
partway through never loses your progress -- just re-run and it picks up fresh
on a new sample, or you can inspect however far it got in the CSV.

Usage:
    python evaluate.py
"""
import csv
import random
from pathlib import Path
from tqdm import tqdm
import config
from data_loader import load_medqa, load_pubmedqa
from retriever import HybridRetriever
from generator import answer_medqa, answer_pubmedqa
from vector_store import load_vectorstore

random.seed(config.RANDOM_SEED)

RESULTS_DIR = Path("./results")
RESULTS_DIR.mkdir(exist_ok=True)


def sample(dataset, n):
    items = list(dataset)
    return random.sample(items, min(n, len(items)))


def _append_row(csv_path, row, header):
    is_new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(header)
        writer.writerow(row)


def evaluate_medqa(retriever, n=config.SAMPLE_SIZE_PER_DATASET):
    ds = load_medqa()["test"]
    items = sample(ds, n)
    csv_path = RESULTS_DIR / "medqa_results.csv"

    correct_kg, correct_baseline, done = 0, 0, 0
    for item in tqdm(items, desc="MedQA"):
        question = item["question"]
        options = item["options"]
        gold = item["answer_idx"]

        retrieval = retriever.retrieve(question)
        pred_kg = answer_medqa(question, options, retrieval["kg_facts"], retrieval["documents"], use_kg=True)
        pred_baseline = answer_medqa(question, options, [], retrieval["documents"], use_kg=False)

        correct_kg += int(pred_kg == gold)
        correct_baseline += int(pred_baseline == gold)
        done += 1

        _append_row(
            csv_path,
            [question[:150], gold, pred_kg, pred_baseline, int(pred_kg == gold), int(pred_baseline == gold)],
            header=["question", "gold", "pred_kg", "pred_baseline", "kg_correct", "baseline_correct"],
        )
        print(f"  [{done}/{len(items)}] running acc -> KG-RAG={correct_kg/done:.1%}  Baseline={correct_baseline/done:.1%}")

    return {"dataset": "MedQA", "n": done,
            "kg_rag_accuracy": correct_kg / done, "baseline_accuracy": correct_baseline / done}


def evaluate_pubmedqa(retriever, n=config.SAMPLE_SIZE_PER_DATASET):
    labeled, _ = load_pubmedqa()
    ds = labeled["test"] if "test" in labeled else labeled["train"]
    items = sample(ds, n)
    csv_path = RESULTS_DIR / "pubmedqa_results.csv"

    correct_kg, correct_baseline, done = 0, 0, 0
    for item in tqdm(items, desc="PubMedQA"):
        question = item["question"]
        gold = item["final_decision"]

        retrieval = retriever.retrieve(question)
        pred_kg = answer_pubmedqa(question, retrieval["kg_facts"], retrieval["documents"], use_kg=True)
        pred_baseline = answer_pubmedqa(question, [], retrieval["documents"], use_kg=False)

        correct_kg += int(pred_kg == gold)
        correct_baseline += int(pred_baseline == gold)
        done += 1

        _append_row(
            csv_path,
            [question[:150], gold, pred_kg, pred_baseline, int(pred_kg == gold), int(pred_baseline == gold)],
            header=["question", "gold", "pred_kg", "pred_baseline", "kg_correct", "baseline_correct"],
        )
        print(f"  [{done}/{len(items)}] running acc -> KG-RAG={correct_kg/done:.1%}  Baseline={correct_baseline/done:.1%}")

    return {"dataset": "PubMedQA", "n": done,
            "kg_rag_accuracy": correct_kg / done, "baseline_accuracy": correct_baseline / done}


def main():
    for f in [RESULTS_DIR / "medqa_results.csv", RESULTS_DIR / "pubmedqa_results.csv"]:
        if f.exists():
            f.unlink()

    vectorstore = load_vectorstore()
    retriever = HybridRetriever(vectorstore=vectorstore)

    results = []
    try:
        results.append(evaluate_medqa(retriever))
        results.append(evaluate_pubmedqa(retriever))
    finally:
        print("\n=== RESULTS (so far) ===")
        for r in results:
            print(f"{r['dataset']} (n={r['n']}): "
                  f"KG-RAG={r['kg_rag_accuracy']:.2%}  Baseline={r['baseline_accuracy']:.2%}  "
                  f"Improvement={(r['kg_rag_accuracy']-r['baseline_accuracy'])*100:+.1f}pp")
        print(f"\nPer-question results saved in: {RESULTS_DIR.resolve()}")
        retriever.close()

    return results


if __name__ == "__main__":
    main()