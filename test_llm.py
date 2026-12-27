from generator import answer_pubmedqa

kg_facts = [{"source": "Diabetes Mellitus", "target": "Foot Ulcer", "relations": ["HAS_COMPLICATION"]}]
docs = []

answer = answer_pubmedqa("Can diabetes cause foot ulcers?", kg_facts, docs, use_kg=True)
print("Answer:", answer)