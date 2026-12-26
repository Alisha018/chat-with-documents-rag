# Chat with Your Documents — RAG Application

A local Retrieval-Augmented Generation (RAG) application. Upload PDF documents, ask questions in natural language, retrieve relevant passages using vector similarity, and generate answers with a local Ollama model.

## Features

- Upload multiple text-based PDF files.
- Extract text page-by-page and preserve source page numbers.
- Split text into overlapping chunks.
- Create semantic embeddings using Sentence Transformers.
- Store and search vectors using FAISS.
- Generate grounded answers using Ollama (`qwen2.5:3b`).
- Display source files and page numbers for retrieved context.
- Adjustable chunk size, overlap and number of retrieved chunks.

## Architecture

1. **Ingestion:** PDF files are uploaded and text is extracted page-by-page.
2. **Chunking:** Long page text is split into smaller overlapping sections.
3. **Embedding:** Each section is converted into a numerical vector using `all-MiniLM-L6-v2`.
4. **Indexing:** FAISS stores the vectors for similarity search.
5. **Retrieval:** A user's question is embedded and the closest document chunks are retrieved.
6. **Generation:** Retrieved context and the question are sent to Ollama.
7. **Answer:** The model responds using the supplied context; the UI shows source file and page references.

## Requirements

- Python 3.10 or 3.11 recommended.
- Ollama installed and running.
- Internet connection for the first download of the embedding model and Python packages.

## Setup on macOS

```bash
# 1. Create and enter the project folder
cd chat-with-documents-rag

# 2. Create a virtual environment
python3 -m venv .venv

# 3. Activate it
source .venv/bin/activate

# 4. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 5. Download the local language model
ollama pull qwen2.5:3b

# 6. Start Ollama (if it is not already running)
ollama serve

# 7. In another terminal, from the project folder, start Streamlit
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## How to use

1. Upload one or more text-based PDF documents.
2. Click **Process documents**.
3. Wait for extraction, embedding and indexing to finish.
4. Ask a question in the chat box.
5. Expand **Sources used** to inspect the file and page references.

## Important limitations

- This starter version handles text-based PDFs. Scanned PDFs need OCR, which is not included yet.
- The vector index is held in memory and is rebuilt when documents are processed again.
- Answers depend on the quality of extracted text and retrieved chunks.
- Source references identify the retrieved pages; they do not guarantee that every generated claim is correct. Verify important answers against the original document.
- This is a local learning/demo application, not a production document security system.

## Suggested future improvements

- OCR support for scanned PDFs.
- DOCX and TXT uploads.
- Persistent vector database.
- Chat history and document management.
- Better chunking and retrieval evaluation.
- Hybrid search (keyword + semantic).
- Authentication, file-size limits and production deployment.

## Interview explanation

"This application demonstrates Retrieval-Augmented Generation. Instead of asking the language model to answer from its general training data, I first retrieve relevant chunks from the user's uploaded documents using semantic similarity. I then pass those chunks as context to a local language model, which generates an answer grounded in the retrieved content. I use embeddings to represent text numerically and FAISS for efficient vector similarity search."
