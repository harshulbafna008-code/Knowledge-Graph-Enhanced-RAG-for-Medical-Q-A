"""
Maps free-text questions to knowledge graph entity IDs using word-overlap
matching -- necessary because real KGs (like PrimeKG) use precise clinical
names ("type 2 diabetes mellitus") that rarely appear verbatim in casual
question text ("diabetic patient"). We match on shared significant words
instead of exact phrases.
"""
import csv
import re
import pickle
from pathlib import Path
from collections import defaultdict

STOPWORDS = {
    "patient", "patients", "presents", "presenting", "treatment", "treatments",
    "recommended", "disease", "disorder", "syndrome", "condition", "following",
    "which", "what", "with", "that", "this", "have", "shows", "showing", "after",
    "year", "years", "most", "likely", "diagnosis", "management", "therapy",
}


def _stem(word: str):
    """Very simple stemmer: strips common suffixes so 'diabetic'/'diabetes',
    'anticoagulants'/'coagulation' etc. share a root for matching purposes."""
    for suffix in ("ation", "ations", "ic", "ics", "ies", "ing", "ers", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _tokenize(text: str):
    words = re.findall(r"[a-z]+", text.lower())
    words = [w for w in words if len(w) >= 4 and w not in STOPWORDS]
    return [_stem(w) for w in words]


def _build_index(nodes_csv: str):
    """Maps each significant word -> list of (entity_id, name, word_count)."""
    index = defaultdict(list)
    with open(nodes_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            eid, name = row["entity_id:ID"], row.get("name", "")
            if not name:
                continue
            words = _tokenize(name)
            if not words:
                continue
            for w in set(words):
                index[w].append((eid, name, len(words)))
    return index


def _get_cached_index(nodes_csv: str):
    cache_path = Path(nodes_csv).with_suffix(".index.pkl")
    nodes_path = Path(nodes_csv)
    if cache_path.exists() and cache_path.stat().st_mtime > nodes_path.stat().st_mtime:
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    index = _build_index(nodes_csv)
    with open(cache_path, "wb") as f:
        pickle.dump(index, f)
    return index


def _word_matches(query_stem: str, index_word: str, min_prefix: int = 5):
    """True if stems are equal, or share a long enough common prefix/substring
    (handles cases like 'anticoagulant' vs 'coagulation')."""
    if query_stem == index_word:
        return True
    if len(query_stem) >= min_prefix and len(index_word) >= min_prefix:
        if query_stem in index_word or index_word in query_stem:
            return True
    return False


def link_keyword(text: str, nodes_csv: str = "../sample_kg/nodes.csv",
                  max_matches: int = 5, min_overlap: int = 2):
    index = _get_cached_index(nodes_csv)
    query_words = set(_tokenize(text))

    scores = {}
    for qw in query_words:
        for index_word, entries in index.items():
            if not _word_matches(qw, index_word):
                continue
            for eid, name, word_count in entries:
                if eid not in scores:
                    scores[eid] = [0, name, word_count]
                scores[eid][0] += 1

    matches = [(eid, overlap, name, wc) for eid, (overlap, name, wc) in scores.items() if overlap >= min_overlap]
    matches.sort(key=lambda m: (-m[1], m[3]))

    return [eid for eid, _, _, _ in matches[:max_matches]]


def link_quickumls(text: str, quickumls_fp: str):
    from quickumls import QuickUMLS
    matcher = QuickUMLS(quickumls_fp=quickumls_fp)
    matches = matcher.match(text, best_match=True, ignore_syntax=False)
    return [m[0]["cui"] for m in matches if m]


if __name__ == "__main__":
    sample_q = "A diabetic patient on anticoagulants presents with a foot ulcer. What is the recommended treatment?"
    cuis = link_keyword(sample_q, nodes_csv="primekg_full/nodes.csv", max_matches=15)

    nodes = {}
    with open("primekg_full/nodes.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            nodes[row["entity_id:ID"]] = row["name"]

    print("Matched entity IDs:", cuis)
    print("Matched entity names:", [nodes.get(c) for c in cuis])