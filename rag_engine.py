import chromadb
from sentence_transformers import SentenceTransformer
import torch
import json
import ollama
from config import VECTOR_DB_DIR, CHROMA_COLLECTION_NAME, EMBED_MODEL_NAME, DEVICE, OLLAMA_MODEL


# -------------------------------------------------------
# INIT: ChromaDB + Embedding Model
# -------------------------------------------------------

client = chromadb.PersistentClient(path=VECTOR_DB_DIR)

collection = client.get_or_create_collection(
    name=CHROMA_COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
    embedding_function=None    # We provide embeddings manually
)

embed_model = SentenceTransformer(EMBED_MODEL_NAME, device=DEVICE)


# -------------------------------------------------------
# Helper: Embed text
# -------------------------------------------------------

def embed_text(text: str):
    """Convert query text into embedding vector."""
    return embed_model.encode([text], convert_to_numpy=True)[0]


# -------------------------------------------------------
# Retrieve top-k chunks from Chroma
# -------------------------------------------------------

def search_chunks(query: str, top_k: int = 5):
    query_emb = embed_text(query)

    results = collection.query(
        query_embeddings=[query_emb.tolist()],
        n_results=top_k
    )

    if not results or "documents" not in results:
        return []

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    combined = []

    for doc, meta in zip(docs, metas):
        combined.append(f"Source: {meta.get('file', 'unknown')}\n{doc}")

    return combined


# -------------------------------------------------------
# Build RAG prompt
# -------------------------------------------------------

def build_prompt(user_query: str, contexts: list):
    context_block = "\n\n----\n\n".join(contexts)

    return f"""
You are an AI oncology expert.

Your task is to answer ONLY using factual information from the context below.

User Question:
{user_query}

Relevant Context:
{context_block}

Instructions:
- Do NOT hallucinate.
- If an answer cannot be found in the context, say "The provided data does not contain enough information."
- Keep the answer medically safe, factual, concise.
"""


# -------------------------------------------------------
# LLM Generation (Ollama local model)
# -------------------------------------------------------

def generate_answer(prompt: str):
    """
    Call Ollama locally (e.g., llama3, mistral, granite-code etc.)
    Make sure OLLAMA_MODEL is installed using:
        ollama pull <model-name>
    """
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]


# -------------------------------------------------------
# Full RAG Pipeline
# -------------------------------------------------------

def answer_query(query: str):
    contexts = search_chunks(query)

    if not contexts:
        return {
            "query": query,
            "answer": "No relevant biomedical context found in the vector store.",
            "context_used": []
        }

    prompt = build_prompt(query, contexts)
    answer = generate_answer(prompt)

    return {
        "query": query,
        "context_used": contexts,
        "answer": answer
    }

