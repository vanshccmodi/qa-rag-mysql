from fastapi import FastAPI, UploadFile, File
import json

from db import get_db_connection
from embeddings import semantic_chunking, embedding_model
from retrieval import retrieve_top_chunks
from llm import build_context_string, call_llm

app = FastAPI(title="RAG QA System")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    text = (await file.read()).decode("utf-8")

    chunks = semantic_chunking(text)
    embeddings = embedding_model.encode(chunks)

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            cursor.execute(
                "INSERT INTO chunks (document, chunk_id, text, embedding) VALUES (%s, %s, %s, %s)",
                (file.filename, i, chunk, json.dumps(emb.tolist()))
            )
        conn.commit()
    finally:
        cursor.close()
        conn.close()
    return {"chunks_ingested": len(chunks)}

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

    # Confidence Score Logic
    best_score = float(top_chunks[0][0])
    CONFIDENCE_THRESHOLD = 0.35  # Adjust based on testing

    if best_score < CONFIDENCE_THRESHOLD:
         return {
            "question": question, 
            "answer": "I don't know based on the provided context", 
            "evidence": [], 
            "confidence": best_score
        }

    context_str = build_context_string(top_chunks)
    answer = call_llm(context_str, question)

    # Filtering Logic: If LLM says "I don't know", remove evidence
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

@app.post("/reset")
def reset_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("TRUNCATE TABLE chunks")
        conn.commit()
    finally:
        cursor.close()
        conn.close()
    return {"status": "Database cleared"}

@app.get("/view")
def view_db(limit: int = 50):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(f"SELECT id, document, chunk_id, left(text, 200) as text FROM chunks ORDER BY id DESC LIMIT {limit}")
        rows = cursor.fetchall()
        return [{"id": r[0], "document": r[1], "chunk_id": r[2], "text_snippet": r[3]} for r in rows]
    finally:
        cursor.close()
        conn.close()
