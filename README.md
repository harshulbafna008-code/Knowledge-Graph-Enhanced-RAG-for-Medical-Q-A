# KG-RAG: Knowledge Graph Enhanced Retrieval-Augmented Generation for Medical Question Answering
 
A research project exploring whether combining conventional semantic text retrieval with structured medical knowledge (UMLS) improves the accuracy, faithfulness, and explainability of LLM-based medical question answering.
 
Conventional Retrieval-Augmented Generation (RAG) grounds LLM answers in retrieved text, but retrieves purely by semantic similarity — it has no explicit understanding of relationships between medical entities (which drug treats which disease, which symptoms indicate which condition, etc.). This project augments a standard RAG pipeline with a parallel **Knowledge Graph retrieval path** sourced from UMLS, fusing both text and graph evidence into a single context before generation.
 
---
 
## Table of Contents
 
- [Motivation](#motivation)
- [System Architecture](#system-architecture)
- [Pipeline Steps](#pipeline-steps)
- [Datasets & Knowledge Source](#datasets--knowledge-source)
- [Experimental Design](#experimental-design)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Future Work](#future-work)
- [References](#references)
- [Author](#author)
 
---
 
## Motivation
 
- LLMs can hallucinate medically unsupported claims, especially on questions requiring multi-step reasoning.
- Conventional RAG improves grounding but misses explicit relational facts (e.g. drug–disease, symptom–condition links).
- Knowledge Graphs like UMLS encode exactly these relationships — this project tests whether adding them to RAG genuinely improves Medical QA, rather than assuming it does.
 
---
 
## System Architecture
 
```
                        ┌─────────────────────┐
                        │   Medical Question   │
                        └──────────┬───────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │   Query Processing    │
                        │ (cleaning, entity ID)  │
                        └──────────┬───────────┘
                                   │
                 ┌─────────────────┴─────────────────┐
                 ▼                                     ▼
   ┌───────────────────────┐             ┌───────────────────────┐
   │   SEMANTIC RETRIEVAL   │             │  KNOWLEDGE GRAPH       │
   │       (Text Path)      │             │  RETRIEVAL (KG Path)   │
   ├───────────────────────┤             ├───────────────────────┤
   │ Question embedding     │             │ Entity linking         │
   │ → FAISS vector search  │             │ → k-hop subgraph       │
   │ → Top-k passages       │             │ → Triple ranking       │
   └───────────┬───────────┘             └───────────┬───────────┘
               │                                      │
               └──────────────────┬───────────────────┘
                                   ▼
                        ┌─────────────────────┐
                        │    CONTEXT FUSION     │
                        │ (merge + cap length)   │
                        └──────────┬───────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │   LLM GENERATION       │
                        │  (Groq, temp = 0)      │
                        └──────────┬───────────┘
                                   │
                                   ▼
                        ┌─────────────────────┐
                        │ Evidence-Grounded      │
                        │ Final Answer            │
                        └─────────────────────┘
```
 
---
 
## Pipeline Steps
 
1. User submits a medical question.
2. Question is preprocessed; medical entities are identified.
3. Question is semantically embedded.
4. Relevant passages are retrieved from a FAISS vector index.
5. Identified entities are linked to UMLS Concept Unique Identifiers (CUIs).
6. A k-hop subgraph is retrieved around the linked entities.
7. Text passages and KG triples are fused into one structured prompt.
8. The fused context + question is passed to the LLM.
9. The LLM generates the final, evidence-grounded answer.
10. The answer is evaluated against ground truth and retrieved evidence.
 
---
 
## Datasets & Knowledge Source
 
| Resource | Type | Purpose |
|---|---|---|
| [MedQA](https://github.com/jind11/MedQA) | Medical QA | Multiple-choice questions from medical licensing exams (~12,723 questions) |
| [PubMedQA](https://pubmedqa.github.io/) | Biomedical QA | Yes/No/Maybe questions grounded in PubMed abstracts |
| [UMLS](https://www.nlm.nih.gov/research/umls/) | Knowledge Graph | 200+ integrated biomedical vocabularies — entities & relationships (requires free UTS account) |
 
> **Note:** If UMLS access/download is blocked, [PrimeKG](https://github.com/mims-harvard/PrimeKG) (no license required, Harvard Dataverse) can be used as a drop-in alternative knowledge graph source.
 
---
 
## Experimental Design
 
To isolate the contribution of the Knowledge Graph, three configurations are compared under identical conditions:
 
| Configuration | Description |
|---|---|
| **A — Baseline LLM** | Question answered directly, no retrieval |
| **B — Conventional RAG** | Question answered using only retrieved text passages |
| **C — Proposed KG-RAG** | Question answered using fused text + KG evidence |
 
---
 
## Project Structure
 
```
kg_rag_medical/
├── data/
│   ├── medqa/
│   ├── pubmedqa/
│   └── umls/
├── kg/
│   ├── build_graph.py
│   ├── entity_linker.py
│   └── subgraph_retriever.py
├── rag/
│   ├── indexer.py
│   └── retriever.py
├── fusion/
│   └── prompt_builder.py
├── generation/
│   └── groq_client.py
├── evaluation/
│   └── evaluator.py
├── main.py
├── config.py
├── requirements.txt
└── README.md
```
 
---
 
## Installation
 
```bash
git clone https://github.com/harshulbafna008-code/kg-rag-medical-qa.git
cd kg-rag-medical-qa
 
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
 
pip install -r requirements.txt --break-system-packages
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.3/en_core_sci_sm-0.5.3.tar.gz
```
 
**Required accounts/keys:**
- Free [UTS account](https://uts.nlm.nih.gov) for UMLS access
- [Groq API key](https://console.groq.com) for LLM inference
 
Set your API key as an environment variable:
```bash
export GROQ_API_KEY="your_key_here"
```
 
---
 
## Usage
 
```bash
# 1. Build the Knowledge Graph from UMLS files
python kg/build_graph.py --mrrel data/umls/MRREL.RRF --mrconso data/umls/MRCONSO.RRF
 
# 2. Build the text retrieval index
python rag/indexer.py --corpus data/pubmedqa/contexts.jsonl
 
# 3. Run the full pipeline on a test set
python main.py --config config.py --mode kg_rag --dataset medqa
 
# 4. Run baselines for comparison
python main.py --mode llm_only --dataset medqa
python main.py --mode rag_only --dataset medqa
```
 
---
 
## Evaluation Metrics
 
- **Accuracy, Precision, Recall, F1-score** — answer correctness
- **Retrieval relevance** — quality of retrieved passages/triples
- **Answer faithfulness** — whether the answer is actually supported by retrieved evidence
- **Qualitative error analysis** — where/why KG-RAG helps or fails relative to baselines
 
---
 
## Results
 
> Experiments in progress — this section will be updated with accuracy tables once evaluation is complete on MedQA and PubMedQA across all three configurations (LLM-only / RAG / KG-RAG).
 
| Configuration | MedQA Accuracy | PubMedQA Accuracy |
|---|---|---|
| LLM-only | TBD | TBD |
| Conventional RAG | TBD | TBD |
| KG-RAG (proposed) | TBD | TBD |
 
---
 
## Tech Stack
 
- **Language:** Python 3.x
- **NLP/Entity Linking:** SciSpacy, UMLS linker
- **Graph:** NetworkX
- **Embeddings:** Sentence-Transformers (PubMedBERT-based)
- **Vector Search:** FAISS
- **LLM Inference:** Groq API
- **Knowledge Source:** UMLS Metathesaurus (or PrimeKG as an alternative)
 
---
 
## Future Work
 
- Improve medical entity linking accuracy
- Explore Graph Neural Networks (GAT/GCN) for KG reasoning instead of static k-hop traversal
- Evaluate on larger, more diverse clinical QA datasets
- Investigate citation-based answer verification
 
---
 
## References
 
- Lewis et al. (2020) — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
- Lee et al. (2020) — *BioBERT*
- Bodenreider (2004) — *UMLS*
- Yasunaga et al. (2021) — *QA-GNN*
- Edge et al. (2024) — *GraphRAG*
- Zhao et al. (2025) — *MedRAG*
- Chen & Chen (2026) — *Co-MedGraphRAG*
- Wu et al. (2025) — *Medical Graph RAG (MedGraphRAG)*, ACL 2025
 
---
 
## Author
 
**Harshul Bafna**
Computer Science & Engineering (IoT & Information Security), Manipal University Jaipur
Research Intern, IIT Jodhpur
 
- GitHub: [@harshulbafna008-code](https://github.com/harshulbafna008-code)
- LinkedIn: [harshul-bafna](https://linkedin.com/in/harshul-bafna-5073a2370)
- Email: bafnaharshul@gmail.com
 
---
 
## License
 
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
 
