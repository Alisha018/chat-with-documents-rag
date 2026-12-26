import requests
from .ingest import get_embedding_model

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"


def retrieve_chunks(question, index, chunks, top_k=4):
    """Find the top-k most semantically similar document chunks."""
    model = get_embedding_model()
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(query_embedding, min(top_k, len(chunks)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        result = chunks[int(idx)].copy()
        result["score"] = float(score)
        results.append(result)

    return results


def generate_answer(question, retrieved_chunks):
    """Ask Ollama to answer using only the retrieved document context."""
    context_parts = []
    for item in retrieved_chunks:
        context_parts.append(
            f"[Source: {item['file']}, page {item['page']}]\n{item['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a helpful assistant that answers questions about uploaded documents.

Use only the CONTEXT below to answer the QUESTION.
If the answer is not present in the context, clearly say:
"I couldn't find that information in the uploaded documents."
Do not invent facts. Keep the answer clear and concise.
Mention relevant source file names and page numbers in your answer when useful.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1}
        },
        timeout=180
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def answer_question(question, index, chunks, top_k=4):
    retrieved = retrieve_chunks(question, index, chunks, top_k)
    answer = generate_answer(question, retrieved)

    # Keep one source entry per file/page pair.
    unique_sources = []
    seen = set()
    for item in retrieved:
        key = (item["file"], item["page"])
        if key not in seen:
            seen.add(key)
            unique_sources.append({
                "file": item["file"],
                "page": item["page"],
                "preview": item["text"][:240].replace("\n", " ")
            })

    return {"answer": answer, "sources": unique_sources}
