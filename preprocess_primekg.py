"""
Converts Harvard PrimeKG's kg.csv into the same nodes.csv / relations.csv
format used by kg_store.py (KnowledgeGraph), so no other code needs to change.

PrimeKG columns: relation, display_relation, x_index, x_id, x_type, x_name,
                  x_source, y_index, y_id, y_type, y_name, y_source

Usage:
    python preprocess_primekg.py --kg_csv "C:\\path\\to\\kg.csv" --out_dir ./primekg_processed
"""
import argparse
import pandas as pd
from pathlib import Path

# Keep only node types relevant to medical QA.
RELEVANT_NODE_TYPES = {
    "disease", "drug", "symptom", "effect/phenotype",
    "biological_process", "anatomy", "gene/protein"
}

# Keep only relation types that are clinically meaningful (drops noisy
# gene/protein-level relations like protein_protein, bioprocess_protein).
RELEVANT_RELATION_TYPES = {
    "disease_phenotype_positive", "disease_phenotype_negative",
    "drug_effect", "drug_disease", "disease_disease", "phenotype_phenotype",
    "drug_drug", "indication", "contraindication", "off-label use"
}


def main(kg_csv: str, out_dir: str, filter_types: bool = True, max_rows: int = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading PrimeKG csv (this may take a minute for a multi-GB file)...")
    usecols = ["relation", "x_id", "x_type", "x_name", "y_id", "y_type", "y_name"]
    df = pd.read_csv(kg_csv, usecols=usecols, nrows=max_rows)
    print(f"  Loaded {len(df):,} raw edges.")

    if filter_types:
        df = df[df.x_type.isin(RELEVANT_NODE_TYPES) & df.y_type.isin(RELEVANT_NODE_TYPES)]
        print(f"  After node-type filter: {len(df):,} edges.")

        df = df[df.relation.isin(RELEVANT_RELATION_TYPES)]
        print(f"  After relation-type filter: {len(df):,} edges.")

    nodes_x = df[["x_id", "x_name"]].rename(columns={"x_id": "entity_id:ID", "x_name": "name"})
    nodes_y = df[["y_id", "y_name"]].rename(columns={"y_id": "entity_id:ID", "y_name": "name"})
    nodes = pd.concat([nodes_x, nodes_y]).drop_duplicates(subset="entity_id:ID")
    nodes.to_csv(out_dir / "nodes.csv", index=False)
    print(f"  Nodes written: {len(nodes):,}")

    relations = df[["x_id", "relation", "y_id"]].rename(
        columns={"x_id": ":START_ID", "relation": "relation_type", "y_id": ":END_ID"}
    )
    relations.to_csv(out_dir / "relations.csv", index=False)
    print(f"  Relations written: {len(relations):,}")

    print(f"\nDone. Point your retriever at:")
    print(f"  nodes_csv='{out_dir / 'nodes.csv'}'")
    print(f"  relations_csv='{out_dir / 'relations.csv'}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kg_csv", required=True, help="Path to PrimeKG's kg.csv")
    parser.add_argument("--out_dir", default="./primekg_processed")
    parser.add_argument("--no_filter", action="store_true", help="Keep all node types (much bigger graph)")
    parser.add_argument("--max_rows", type=int, default=None, help="For a quick test run on a subset first")
    args = parser.parse_args()
    main(args.kg_csv, args.out_dir, filter_types=not args.no_filter, max_rows=args.max_rows)