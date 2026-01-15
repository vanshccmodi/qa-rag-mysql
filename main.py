from fastapi import FastAPI, UploadFile, File, HTTPException
import numpy as np

from db import conn, cursor
from embeddings import semantic_chunking, embedding_model
from retrieval import retrieve_top_chunks
from llm import build_context_string, call_llm

app = FastAPI(title="RAG QA System")

MAX_FILE_SIZE = 2 * 1024 * 1024  # 2 MB


# -------------------------------------------------
# Health Check
# -------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


# -------------------------------------------------
# Ingest Document (Safe + Deduplicated)
# -------------------------------------------------
@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):

    # -------- File validation --------
    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt files are supported")

    contents = await file.read()

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File size exceeds 2MB limit")

    try:
        text = contents.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Invalid UTF-8 text file")

    # -------- Transaction start --------
    try:
        conn.begin()

        # Remove old document chunks
        cursor.execute(
            "DELETE FROM chunks WHERE document = %s",
            (file.filename,)
        )

        # Semantic chunking
        chunks = semantic_chunking(text)

        if not chunks:
            raise HTTPException(status_code=400, detail="No valid text chunks found")

        # Embedding generation
        embeddings = embedding_model.encode(chunks)

        # Insert chunks
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            cursor.execute(
                """
                INSERT INTO chunks (document, chunk_id, text, embedding)
                VALUES (%s, %s, %s, %s)
                """,
                (
                    file.filename,
                    i,
                    chunk,
                    np.asarray(emb, dtype=np.float32).tobytes()
                )
            )

        conn.commit()

    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return {
        "document": file.filename,
        "chunks_ingested": len(chunks),
        "status": "Ingestion successful"
    }


# -------------------------------------------------
# Ask Question
# -------------------------------------------------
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

    evidence = []
    if "I don't know" not in answer:
        evidence = [
            {
                "document": d,
                "chunk_id": cid,
                "text": t,
                "score": float(s)
            }
            for s, d, cid, t in top_chunks
        ]

    return {
        "question": question,
        "answer": answer,
        "evidence": evidence,
        "confidence": best_score
    }


# -------------------------------------------------
# Reset Database (DEV ONLY)
# -------------------------------------------------
@app.post("/reset")
def reset_db():
    cursor.execute("TRUNCATE TABLE chunks")
    conn.commit()
    return {"status": "Database cleared"}
