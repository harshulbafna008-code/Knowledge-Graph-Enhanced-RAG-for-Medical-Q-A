"""
Loads the small sample_kg/ CSVs into Neo4j so you can test the whole pipeline
end-to-end BEFORE your UMLS access comes through.

Usage:
    python load_sample_kg.py
"""
import csv
from neo4j import GraphDatabase
import config


def load_nodes(tx, nodes):
    tx.run(
        """
        UNWIND $nodes AS node
        MERGE (e:Entity {entity_id: node.entity_id})
        SET e.name = node.name
        """,
        nodes=nodes,
    )


def load_relations(tx, relations):
    tx.run(
        """
        UNWIND $relations AS rel
        MATCH (a:Entity {entity_id: rel.start_id})
        MATCH (b:Entity {entity_id: rel.end_id})
        MERGE (a)-[r:RELATED_TO {relation_type: rel.relation_type}]->(b)
        """,
        relations=relations,
    )


def main():
    with open("../sample_kg/nodes.csv") as f:
        nodes = [{"entity_id": r["entity_id:ID"], "name": r["name"]} for r in csv.DictReader(f)]

    with open("../sample_kg/relations.csv") as f:
        relations = [
            {"start_id": r[":START_ID"], "relation_type": r["relation_type"], "end_id": r[":END_ID"]}
            for r in csv.DictReader(f)
        ]

    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
    with driver.session() as session:
        session.execute_write(load_nodes, nodes)
        session.execute_write(load_relations, relations)
    driver.close()
    print(f"Loaded {len(nodes)} nodes and {len(relations)} relations into Neo4j.")


if __name__ == "__main__":
    main()
