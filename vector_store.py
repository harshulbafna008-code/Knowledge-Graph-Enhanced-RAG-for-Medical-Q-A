"""
Builds a Chroma vector store from PubMedQA contexts for semantic retrieval.

Usage:
    python vector_store.py   # builds and persists the store
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import config


def build_vectorstore(texts, persist_directory=config.CHROMA_DIR):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.create_documents(texts)

    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    vectorstore = Chroma.from_documents(docs, embeddings, persist_directory=persist_directory)
    vectorstore.persist()
    print(f"Vector store built with {len(docs)} chunks at {persist_directory}")
    return vectorstore


def load_vectorstore(persist_directory=config.CHROMA_DIR):
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return Chroma(persist_directory=persist_directory, embedding_function=embeddings)


if __name__ == "__main__":
    from data_loader import load_pubmedqa

    labeled, _ = load_pubmedqa()
    contexts = []
    for item in labeled["train"]:
        ctx = item.get("context", {})
        if isinstance(ctx, dict) and "contexts" in ctx:
            contexts.extend(ctx["contexts"])
        elif isinstance(ctx, str):
            contexts.append(ctx)

    build_vectorstore(contexts)
