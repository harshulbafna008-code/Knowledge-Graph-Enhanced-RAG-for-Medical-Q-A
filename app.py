"""
Streamlit demo: shows entity extraction, KG facts, retrieved passages, and the
final generated answer -- this is what you show in your project defense/viva.

Usage:
    streamlit run app.py
"""
# pyrefly: ignore [missing-import]
import streamlit as st
from retriever import HybridRetriever
from generator import answer_open
from vector_store import load_vectorstore

st.set_page_config(page_title="KG-RAG Medical QA", layout="wide")
st.title("🩺 Knowledge Graph Enhanced RAG — Medical QA")

@st.cache_resource
def get_retriever():
    try:
        vs = load_vectorstore()
    except Exception:
        vs = None
    return HybridRetriever(vectorstore=vs)

retriever = get_retriever()

question = st.text_input(
    "Ask a medical question:",
    placeholder="A diabetic patient on anticoagulants presents with a foot ulcer. What is the recommended treatment?"
)

if question:
    with st.spinner("Retrieving knowledge..."):
        result = retriever.retrieve(question)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔗 Extracted Entities")
        st.write(result["entities"] or "None matched")

        st.subheader("🧠 Knowledge Graph Facts")
        if result["kg_facts"]:
            for f in result["kg_facts"]:
                st.write(f"**{f['source']}** —[{', '.join(f['relations'])}]→ **{f['target']}**")
        else:
            st.write("No KG facts retrieved.")

    with col2:
        st.subheader("📄 Retrieved Passages")
        if result["documents"]:
            for d in result["documents"]:
                st.write(d.page_content)
        else:
            st.write("No passages retrieved (vector store not loaded).")

    st.subheader("💬 Generated Answer")
    with st.spinner("Generating answer..."):
        answer = answer_open(question, result["kg_facts"], result["documents"], use_kg=True)
    st.success(answer)
