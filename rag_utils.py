"""Core RAG helper functions using Gemini embeddings, FAISS, and Gemini Q&A."""

import os

import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

# Verified against official Google Gemini API documentation:
# - gemini-embedding-001: Dedicated text embedding model (3,072 dimensions by default).
# - gemini-4-hydrogen: Default high-speed general-purpose Gemini generation model.
EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-4-hydrogen"


def get_client():
    """Load GEMINI_API_KEY from .env and return an initialized Gemini client."""
    # Load variables from a local .env file if one exists.
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and add your real Gemini API key."
        )

    try:
        return genai.Client(api_key=api_key)
    except Exception as exc:
        raise ValueError(f"Could not initialize the Gemini client: {exc}") from exc


def embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"):
    """Convert a list of text strings into a 2D float32 NumPy array of embeddings."""
    if not isinstance(texts, list) or not texts:
        raise ValueError("texts must be a non-empty list of strings.")

    cleaned_texts = []
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Every item in texts must be a non-empty string.")
        cleaned_texts.append(text.strip())

    client = get_client()
    all_vectors = []
    config = types.EmbedContentConfig(task_type=task_type) if task_type else None

    # Process in batches so larger PDFs stay well below per-request batch limits.
    batch_size = 50
    try:
        for start in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[start : start + batch_size]
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=config,
            )
            if not response.embeddings or len(response.embeddings) != len(batch):
                raise ValueError(
                    "The Gemini API did not return one embedding per input text."
                )

            for item in response.embeddings:
                all_vectors.append(item.values)
    except APIError as exc:
        raise RuntimeError(
            f"Gemini embedding request failed ({exc}). "
            "Check that your GEMINI_API_KEY in .env is valid and has quota."
        ) from exc

    # FAISS requires 32-bit floating-point NumPy arrays (float32).
    return np.array(all_vectors, dtype="float32")


def build_faiss_index(chunks):
    """Embed PDF chunks and store their vectors in a FAISS IndexFlatL2 index.

    FAISS assigns integer IDs 0, 1, 2, ... in the exact insertion order, so
    position `i` in the returned index maps directly to `chunks[i]`.
    """
    if not chunks:
        raise ValueError("Cannot build a FAISS index from an empty list of chunks.")

    texts = []
    for chunk in chunks:
        text = chunk.get("text", "")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Every chunk must contain non-empty 'text'.")
        texts.append(text)

    # Use RETRIEVAL_DOCUMENT so Gemini optimizes chunk vectors for search storage.
    embeddings = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
    vector_dimension = embeddings.shape[1]

    # IndexFlatL2 stores vectors exactly and searches using Euclidean (L2) distance.
    index = faiss.IndexFlatL2(vector_dimension)
    index.add(embeddings)
    return index


def search_chunks(query, index, chunks, top_k=3):
    """Embed a user question and return the top_k most similar PDF chunks."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Question must be a non-empty string.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    # Handle empty indexes or missing chunk lists gracefully.
    if index is None or index.ntotal == 0 or not chunks:
        return []

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index count does not match the number of stored chunks."
        )

    # Use RETRIEVAL_QUERY so Gemini optimizes the question vector for matching documents.
    query_vector = embed_texts([query.strip()], task_type="RETRIEVAL_QUERY")
    if query_vector.shape[1] != index.d:
        raise ValueError(
            f"Query embedding dimension ({query_vector.shape[1]}) does not match "
            f"FAISS index dimension ({index.d})."
        )

    # Search for at most the number of vectors actually stored in FAISS.
    k = min(top_k, index.ntotal)
    distances, indices = index.search(query_vector, k)

    results = []
    for distance, idx in zip(distances[0], indices[0]):
        if idx == -1 or idx >= len(chunks):
            continue

        matched_chunk = chunks[idx]
        results.append(
            {
                "text": matched_chunk["text"],
                "source": matched_chunk["source"],
                "page": matched_chunk["page"],
                "distance": float(distance),
            }
        )

    return results


def generate_answer(question, retrieved_chunks):
    """Ask Gemini to answer the question using only the retrieved PDF chunks."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    if not retrieved_chunks:
        return (
            "I could not find relevant information in the uploaded PDF "
            "to answer that question."
        )

    context_blocks = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk.get("source", "Unknown source")
        page = chunk.get("page", "?")
        text = chunk.get("text", "")
        context_blocks.append(
            f"[Excerpt {idx} | Source: {source}, Page {page}]\n{text}"
        )

    context_text = "\n\n".join(context_blocks)

    prompt = (
        "You are a helpful assistant answering questions strictly from the PDF excerpts below.\n"
        "Follow these rules carefully:\n"
        "1. Use ONLY facts explicitly stated in the PDF Context below.\n"
        "2. Do NOT guess or bring in outside knowledge.\n"
        "3. If the answer cannot be found in the PDF Context, say clearly: "
        "\"I could not find the answer to that question in the provided PDF.\"\n\n"
        f"PDF Context:\n{context_text}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer:"
    )

    client = get_client()
    try:
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )
    except APIError as exc:
        raise RuntimeError(
            f"Gemini answer generation failed ({exc}). "
            "Check that your GEMINI_API_KEY in .env is valid and has quota."
        ) from exc

    answer_text = (response.text or "").strip()
    if not answer_text:
        raise ValueError("Gemini returned an empty answer.")

    return answer_text
