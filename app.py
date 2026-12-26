import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
torch.set_num_threads(1)
import streamlit as st
from rag_app.ingest import build_index
from rag_app.qa import answer_question

st.set_page_config(page_title="Chat with Your Documents", page_icon="📚", layout="wide")

st.title("📚 Chat with Your Documents")
st.caption("A local Retrieval-Augmented Generation (RAG) application powered by Python, FAISS and Ollama.")

with st.sidebar:
    st.header("1. Upload documents")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )
    chunk_size = st.slider("Chunk size (characters)", 300, 1500, 800, 100)
    overlap = st.slider("Chunk overlap (characters)", 0, 300, 120, 20)
    top_k = st.slider("Retrieved chunks per question", 1, 8, 4)

    build_clicked = st.button("Process documents", type="primary", use_container_width=True)

    if build_clicked:
        if not uploaded_files:
            st.warning("Upload at least one PDF first.")
        else:
            with st.spinner("Extracting text, creating embeddings and building the search index..."):
                try:
                    index, chunks = build_index(uploaded_files, chunk_size, overlap)
                    st.session_state["faiss_index"] = index
                    st.session_state["chunks"] = chunks
                    st.session_state["chat_history"] = []
                    st.success(f"Indexed {len(chunks)} text chunks.")
                except Exception as exc:
                    st.error(f"Could not process documents: {exc}")

    if "chunks" in st.session_state:
        st.success(f"Knowledge base ready: {len(st.session_state['chunks'])} chunks")

st.subheader("2. Ask a question")
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

for message in st.session_state["chat_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources used"):
                for source in message["sources"]:
                    st.markdown(f"- **{source['file']}**, page {source['page']}")
                    st.caption(source["preview"])

question = st.chat_input("Ask something about your uploaded documents...")

if question:
    if "faiss_index" not in st.session_state:
        st.warning("Upload and process your documents before asking a question.")
    else:
        st.session_state["chat_history"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching your documents and generating an answer..."):
                try:
                    result = answer_question(
                        question,
                        st.session_state["faiss_index"],
                        st.session_state["chunks"],
                        top_k=top_k
                    )
                    st.markdown(result["answer"])
                    if result["sources"]:
                        with st.expander("Sources used"):
                            for source in result["sources"]:
                                st.markdown(f"- **{source['file']}**, page {source['page']}")
                                st.caption(source["preview"])
                    st.session_state["chat_history"].append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"]
                    })
                except Exception as exc:
                    st.error(f"Something went wrong: {exc}")
                    st.info("Check that Ollama is running and the model is installed. See README.md.")
