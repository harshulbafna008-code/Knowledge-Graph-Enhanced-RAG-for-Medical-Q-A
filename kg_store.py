"""
In-memory knowledge graph using NetworkX -- replaces Neo4j.
No network/firewall dependency, no auth, works everywhere.

Usage:
    from kg_store import KnowledgeGraph
    kg = KnowledgeGraph()
    kg.load_csv("../sample_kg/nodes.csv", "../sample_kg/relations.csv")
    kg.get_subgraph(["C0011849"], hops=2)
"""
import csv
import pickle
import networkx as nx


class KnowledgeGraph:
    def __init__(self):
        self.graph = nx.MultiDiGraph()

    def load_csv(self, nodes_csv: str, relations_csv: str):
        with open(nodes_csv) as f:
            for row in csv.DictReader(f):
                self.graph.add_node(row["entity_id:ID"], name=row["name"])

        with open(relations_csv) as f:
            for row in csv.DictReader(f):
                self.graph.add_edge(
                    row[":START_ID"], row[":END_ID"],
                    relation_type=row["relation_type"]
                )
        print(f"Loaded {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} relations.")

    def get_subgraph(self, entity_ids: list, hops: int = 2, limit: int = 30):
        """Returns facts as a list of {source, target, relations} dicts, like the Neo4j version did."""
        facts = []
        seen = set()
        for eid in entity_ids:
            if eid not in self.graph:
                continue
            # BFS up to `hops` steps, both directions
            undirected = self.graph.to_undirected(as_view=True)
            lengths = nx.single_source_shortest_path_length(undirected, eid, cutoff=hops)
            for target_id in lengths:
                if target_id == eid:
                    continue
                key = tuple(sorted([eid, target_id]))
                if key in seen:
                    continue
                seen.add(key)

                relations = []
                if self.graph.has_edge(eid, target_id):
                    relations += [d["relation_type"] for d in self.graph.get_edge_data(eid, target_id).values()]
                if self.graph.has_edge(target_id, eid):
                    relations += [d["relation_type"] for d in self.graph.get_edge_data(target_id, eid).values()]
                if not relations:
                    continue

                facts.append({
                    "source": self.graph.nodes[eid].get("name", eid),
                    "target": self.graph.nodes[target_id].get("name", target_id),
                    "relations": relations,
                })
                if len(facts) >= limit:
                    return facts
        return facts

    def save(self, path="kg_cache.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self.graph, f)

    def load(self, path="kg_cache.pkl"):
        with open(path, "rb") as f:
            self.graph = pickle.load(f)


if __name__ == "__main__":
    kg = KnowledgeGraph()
    kg.load_csv("../sample_kg/nodes.csv", "../sample_kg/relations.csv")

    # Smoke test: Diabetes (C0011849) and Anticoagulants (C0003232)
    facts = kg.get_subgraph(["C0011849", "C0003232"], hops=2)
    print(f"\nFound {len(facts)} facts:")
    for f in facts:
        print(f"  {f['source']} -[{','.join(f['relations'])}]-> {f['target']}")
