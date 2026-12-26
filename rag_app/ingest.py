import faiss
import numpy as np
import fitz
from sentence_transformers import SentenceTransformer


# A small, widely used sentence embedding model.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model():
    """Load the embedding model. Sentence Transformers caches it locally."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")


def extract_pdf_pages(uploaded_file):
    """Extract text page-by-page so answers can cite the original page."""
    pdf_bytes = uploaded_file.getvalue()
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({
                "text": text,
                "file": uploaded_file.name,
                "page": page_number
            })

    return pages


def split_into_chunks(text, chunk_size=800, overlap=120):
    """Split text into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap

    return chunks


def build_index(uploaded_files, chunk_size=800, overlap=120):
    """Extract, chunk, embed and index all uploaded PDFs."""
    all_chunks = []

    for uploaded_file in uploaded_files:
        pages = extract_pdf_pages(uploaded_file)

        for page in pages:
            page_chunks = split_into_chunks(page["text"], chunk_size, overlap)
            for chunk_number, chunk_text in enumerate(page_chunks, start=1):
                all_chunks.append({
                    "text": chunk_text,
                    "file": page["file"],
                    "page": page["page"],
                    "chunk": chunk_number
                })

    if not all_chunks:
        raise ValueError(
            "No readable text found. This version supports text-based PDFs, "
            "not scanned image-only PDFs."
        )

    model = get_embedding_model()
    texts = [chunk["text"] for chunk in all_chunks]
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index, all_chunks
