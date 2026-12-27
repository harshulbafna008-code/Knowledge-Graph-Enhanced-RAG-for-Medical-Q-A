"""
Core hybrid retrieval logic: combines knowledge graph subgraph retrieval
(via NetworkX, in-memory) with vector-based semantic retrieval.
"""
from kg_store import KnowledgeGraph
from entity_linker import link_keyword


class HybridRetriever:
    def __init__(self, vectorstore=None, nodes_csv="primekg_full/nodes.csv",
             relations_csv="primekg_full/relations.csv",
             use_quickumls=False, quickumls_fp=None):
        self.kg = KnowledgeGraph()
        self.kg.load_csv(nodes_csv, relations_csv)
        self.vectorstore = vectorstore
        self.nodes_csv = nodes_csv
        self.use_quickumls = use_quickumls
        self.quickumls_fp = quickumls_fp

    def close(self):
        pass  # no connection to close with NetworkX

    def _extract_entities(self, question: str):
        if self.use_quickumls:
            from entity_linker import link_quickumls
            return link_quickumls(question, self.quickumls_fp)
        return link_keyword(question, self.nodes_csv)

    def get_kg_context(self, cuis, hops=1, limit=10):
        return self.kg.get_subgraph(cuis, hops=hops, limit=limit)

    def get_vector_context(self, question, k=3):
        if self.vectorstore is None:
            return []
        return self.vectorstore.similarity_search(question, k=k)

    def retrieve(self, question: str):
        cuis = self._extract_entities(question)
        kg_facts = self.get_kg_context(cuis)
        docs = self.get_vector_context(question)
        return {
            "entities": cuis,
            "kg_facts": kg_facts,
            "documents": docs,
        }


if __name__ == "__main__":
    retriever = HybridRetriever(vectorstore=None)
    result = retriever.retrieve(
        "A diabetic patient on anticoagulants presents with a foot ulcer. What is the recommended treatment?"
    )
    print("Entities found:", result["entities"])
    print("KG facts:", result["kg_facts"])
