


import chromadb
from sentence_transformers import SentenceTransformer
import torch
import ollama
from config import VECTOR_DB_DIR, CHROMA_COLLECTION_NAME, EMBED_MODEL_NAME, DEVICE, OLLAMA_MODEL


# -------------------------------------------------------------
# Initialize Chroma + Embedding Model
# -------------------------------------------------------------

client = chromadb.PersistentClient(path=VECTOR_DB_DIR)

collection = client.get_or_create_collection(
    name=CHROMA_COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
    embedding_function=None
)

embed_model = SentenceTransformer(EMBED_MODEL_NAME, device=DEVICE)


def embed_text(text: str):
    return embed_model.encode([text], convert_to_numpy=True)[0]


# -------------------------------------------------------------
# Retrieve top-k relevant chunks
# -------------------------------------------------------------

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

    items = []
    for doc, meta in zip(docs, metas):
        items.append(f"Source: {meta.get('file', 'unknown')}\n{doc}")

    return items



# -------------------------------------------------------------
# Build Improved Prompt for DeepSeek R1
# -------------------------------------------------------------

def build_prompt(user_query: str, contexts: list):
    if contexts:
        context_block = "\n\n----\n\n".join(contexts)

        # RAG MODE
        return f"""
You are an AI oncology assistant.

You MUST follow these rules:
1. Use the provided context as the MAIN source of truth.
2. If the context contains relevant facts → answer using them.
3. If the context is missing something → you MAY use general medical knowledge.
4. DO NOT repeat disclaimers like "consult an oncologist".
5. Keep answers factual, clear, structured, and helpful.

User Question:
{user_query}

Retrieved Context:
{context_block}

Now answer the user clearly.

<think>
First, evaluate if the context contains relevant information.
If yes → ground your answer in it.
If no → provide safe, general medical knowledge.
</think>
"""
    else:
        # NO CONTEXT MODE
        return f"""
You are an AI oncology assistant.

No context is available for this question.
You must answer using:
- Medical knowledge
- Cancer prevention guidelines
- Basic oncology science

RULES:
- DO NOT hallucinate.
- DO NOT repeat generic disclaimers.
- Provide helpful, safe, practical information.
- Structure the answer clearly.

User Question:
{user_query}

<think>
Think step-by-step and provide the best possible answer.
</think>
"""



# -------------------------------------------------------------
# LLM Call
# -------------------------------------------------------------

def generate_answer(prompt: str):
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]



# -------------------------------------------------------------
# Full RAG Pipeline
# -------------------------------------------------------------

def answer_query(query: str):
    contexts = search_chunks(query)

    prompt = build_prompt(query, contexts)
    answer = generate_answer(prompt)

    return {
        "query": query,
        "context_used": contexts,
        "answer": answer
    }
