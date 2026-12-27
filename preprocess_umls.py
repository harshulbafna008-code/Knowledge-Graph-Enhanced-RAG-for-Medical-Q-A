"""
Step 1: Filter raw UMLS Metathesaurus files (MRCONSO.RRF, MRREL.RRF, MRSTY.RRF)
down to the semantic types relevant to our QA domain, and emit Neo4j-ready CSVs.

Usage:
    python preprocess_umls.py --umls_dir /path/to/umls/META --out_dir ./umls_processed

NOTE: You need real UMLS files for this to run (requires a UTS license + download).
Until then, use sample_kg/nodes.csv and sample_kg/relations.csv to test the rest
of the pipeline end-to-end.
"""
import argparse
import pandas as pd
from pathlib import Path

RELEVANT_SEMANTIC_TYPES = [
    "Disease or Syndrome",
    "Pharmacologic Substance",
    "Sign or Symptom",
    "Therapeutic or Preventive Procedure",
    "Body Part, Organ, or Organ Component",
]

MRCONSO_COLS = ["CUI","LAT","TS","LUI","STT","SUI","ISPREF","AUI","SAUI","SCUI","SDUI",
                "SAB","TTY","CODE","STR","SRL","SUPPRESS","CVF","EXTRA"]
MRREL_COLS = ["CUI1","AUI1","STYPE1","REL","CUI2","AUI2","STYPE2","RELA","RUI","SRUI",
              "SAB","SL","RG","DIR","SUPPRESS","CVF","EXTRA"]
MRSTY_COLS = ["CUI","TUI","STN","STY","ATUI","CVF","EXTRA"]


def main(umls_dir: str, out_dir: str):
    umls_dir = Path(umls_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading MRSTY.RRF (semantic types)...")
    sty = pd.read_csv(umls_dir / "MRSTY.RRF", sep="|", header=None, dtype=str,
                       names=MRSTY_COLS, index_col=False)
    relevant_cuis = set(sty[sty.STY.isin(RELEVANT_SEMANTIC_TYPES)].CUI.unique())
    print(f"  Relevant CUIs after semantic-type filter: {len(relevant_cuis):,}")

    print("Loading MRCONSO.RRF (concept names)...")
    conso = pd.read_csv(umls_dir / "MRCONSO.RRF", sep="|", header=None, dtype=str,
                         names=MRCONSO_COLS, index_col=False)
    conso_en = conso[(conso.LAT == "ENG") & (conso.ISPREF == "Y") & (conso.CUI.isin(relevant_cuis))]
    nodes = conso_en[["CUI", "STR"]].drop_duplicates(subset="CUI")
    nodes.columns = ["entity_id:ID", "name"]
    nodes.to_csv(out_dir / "neo4j_nodes.csv", index=False)
    print(f"  Nodes written: {len(nodes):,}")

    print("Loading MRREL.RRF (relations)...")
    rel = pd.read_csv(umls_dir / "MRREL.RRF", sep="|", header=None, dtype=str,
                       names=MRREL_COLS, index_col=False)
    relations = rel[rel.CUI1.isin(relevant_cuis) & rel.CUI2.isin(relevant_cuis)][["CUI1", "REL", "CUI2"]].dropna()
    relations.columns = [":START_ID", "relation_type", ":END_ID"]
    relations.to_csv(out_dir / "neo4j_relations.csv", index=False)
    print(f"  Relations written: {len(relations):,}")

    print("\nDone. Load into Neo4j with:")
    print(f"  neo4j-admin database import full \\")
    print(f"    --nodes=Entity={out_dir}/neo4j_nodes.csv \\")
    print(f"    --relationships=RELATED_TO={out_dir}/neo4j_relations.csv \\")
    print(f"    --overwrite-destination neo4j")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--umls_dir", required=True, help="Path to extracted UMLS META folder")
    parser.add_argument("--out_dir", default="./umls_processed")
    args = parser.parse_args()
    main(args.umls_dir, args.out_dir)
