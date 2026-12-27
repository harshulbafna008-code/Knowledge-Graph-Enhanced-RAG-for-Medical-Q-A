"""
Generates answers for MedQA (multiple choice), PubMedQA (yes/no/maybe), and
open-ended demo questions, using either the full KG-RAG context or a
vector-only baseline.
"""
import time
from langchain_ollama import ChatOllama
import config

llm = ChatOllama(model=config.LLM_MODEL, temperature=0)

MIN_SECONDS_BETWEEN_CALLS = 0.5
_last_call_time = [0.0]


def _throttle():
    elapsed = time.time() - _last_call_time[0]
    if elapsed < MIN_SECONDS_BETWEEN_CALLS:
        time.sleep(MIN_SECONDS_BETWEEN_CALLS - elapsed)
    _last_call_time[0] = time.time()


def _invoke_with_retry(prompt, max_retries=3, base_wait=20):
    for attempt in range(max_retries):
        _throttle()
        try:
            return llm.invoke(prompt)
        except Exception as e:
            msg = str(e).lower()
            if "429" in msg or "rate limit" in msg or "rate_limit" in msg:
                wait = base_wait * (attempt + 1)
                print(f"  Rate limited, waiting {wait}s ({attempt + 1}/{max_retries})...")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Repeated rate limiting. Try again later or switch model in config.py.")


def _extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def _format_context(kg_facts, docs, use_kg=True):
    parts = []
    if use_kg and kg_facts:
        kg_text = "\n".join(
            f"{f['source']} -[{','.join(f['relations'])}]-> {f['target']}" for f in kg_facts
        )
        parts.append(f"Knowledge Graph Facts:\n{kg_text}")
    if docs:
        doc_text = "\n\n".join(d.page_content if hasattr(d, "page_content") else str(d) for d in docs)
        parts.append(f"Reference Passages:\n{doc_text}")
    return "\n\n".join(parts) if parts else "No additional context retrieved."


def answer_medqa(question, options, kg_facts, docs, use_kg=True):
    context = _format_context(kg_facts, docs, use_kg)
    options_text = "\n".join(f"{k}: {v}" for k, v in options.items())
    prompt = f"""You are a medical expert answering a licensing-exam style question.

{context}

Question: {question}
Options:
{options_text}

Respond with ONLY the single correct option letter (A, B, C, or D)."""
    response = _extract_text(_invoke_with_retry(prompt).content).strip()
    return response[:1].upper()


def answer_pubmedqa(question, kg_facts, docs, use_kg=True):
    context = _format_context(kg_facts, docs, use_kg)
    prompt = f"""You are a medical expert answering a research question based on evidence.

{context}

Question: {question}

Respond with ONLY one word: yes, no, or maybe."""
    response = _extract_text(_invoke_with_retry(prompt).content).strip().lower()
    for word in ("yes", "no", "maybe"):
        if word in response:
            return word
    return response


def answer_open(question, kg_facts, docs, use_kg=True):
    """For open-ended demo questions -- gives a full explanatory answer,
    not constrained to yes/no/maybe or multiple choice."""
    context = _format_context(kg_facts, docs, use_kg)
    prompt = f"""You are a medical expert. Answer the following question clearly
and informatively, using the provided context where relevant.

{context}

Question: {question}

Answer:"""
    return _extract_text(_invoke_with_retry(prompt).content).strip()