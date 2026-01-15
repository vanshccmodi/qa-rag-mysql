from fastapi import FastAPI, UploadFile, File
import json
import hashlib

from db import conn, cursor
from embeddings import semantic_chunking, embedding_model
from retrieval import retrieve_top_chunks
from llm import build_context_string, call_llm

app = FastAPI(title="RAG QA System")


# -------------------------
# Utility Functions
# -------------------------

def compute_content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_existing_chunk_count(content_hash: str) -> int:
    cursor.execute(
        "SELECT COUNT(*) FROM chunks WHERE content_hash = %s",
        (content_hash,)
    )
    return cursor.fetchone()[0]


# -------------------------
# Health Check
# -------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


# -------------------------
# Ingest Endpoint
# -------------------------

@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    text = (await file.read()).decode("utf-8")

    # 🔐 Hash content
    content_hash = compute_content_hash(text)

    # 🔁 If already exists, reuse stored data
    existing_count = get_existing_chunk_count(content_hash)
    if existing_count > 0:
        return {
            "status": "reused",
            "document": file.filename,
            "chunks_used": existing_count,
            "message": "Document content already exists, reused stored chunks"
        }

    # 🧩 New document → process normally
    chunks = semantic_chunking(text)
    embeddings = embedding_model.encode(chunks)

    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        cursor.execute(
            """
            INSERT INTO chunks (document, chunk_id, text, embedding, content_hash)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (file.filename, i, chunk, json.dumps(emb.tolist()), content_hash)
        )

    conn.commit()

    return {
        "status": "stored",
        "document": file.filename,
        "chunks_ingested": len(chunks)
    }


# -------------------------
# Ask Endpoint
# -------------------------

@app.post("/ask")
def ask(question: str):
    top_chunks = retrieve_top_chunks(question)

    if not top_chunks:
        return {
            "question": question,
            "answer": "I don't know based on the provided context",
            "evidence": [],
            "confidence": 0.0
        }

    best_score = float(top_chunks[0][0])
    CONFIDENCE_THRESHOLD = 0.35

    if best_score < CONFIDENCE_THRESHOLD:
        return {
            "question": question,
            "answer": "I don't know based on the provided context",
            "evidence": [],
            "confidence": best_score
        }

    context_str = build_context_string(top_chunks)
    answer = call_llm(context_str, question)

    evidence_list = []
    if "I don't know" not in answer:
        evidence_list = [
            {"document": d, "chunk_id": cid, "text": t, "score": float(s)}
            for s, d, cid, t in top_chunks
        ]

    return {
        "question": question,
        "answer": answer,
        "evidence": evidence_list,
        "confidence": best_score
    }


# -------------------------
# Reset Database
# -------------------------

@app.post("/reset")
def reset_db():
    cursor.execute("TRUNCATE TABLE chunks")
    conn.commit()
    return {"status": "Database cleared"}
