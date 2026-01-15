from fastapi import FastAPI, UploadFile, File
import json

from db import conn, cursor
from embeddings import semantic_chunking, embedding_model
from retrieval import retrieve_top_chunks
from llm import build_context_string, call_llm

app = FastAPI(title="RAG QA System")

# -------------------------------------------------
# Health Check
# -------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


# -------------------------------------------------
# Ingest Document (with deduplication)
# -------------------------------------------------
@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    text = (await file.read()).decode("utf-8")

    # Step 1: Remove existing chunks of same document
    cursor.execute(
        "DELETE FROM chunks WHERE document = %s",
        (file.filename,)
    )
    conn.commit()

    # Step 2: Semantic chunking
    chunks = semantic_chunking(text)

    # Step 3: Generate embeddings
    embeddings = embedding_model.encode(chunks)

    # Step 4: Insert chunks (UNIQUE constraint protects duplicates)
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
                json.dumps(emb.tolist())
            )
        )

    conn.commit()

    return {
        "document": file.filename,
        "chunks_ingested": len(chunks),
        "status": "Document ingested successfully"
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

    # Confidence logic
    best_score = float(top_chunks[0][0])
    CONFIDENCE_THRESHOLD = 0.35

    if best_score < CONFIDENCE_THRESHOLD:
        return {
            "question": question,
            "answer": "I don't know based on the provided context",
            "evidence": [],
            "confidence": best_score
        }

    # Build LLM context
    context_str = build_context_string(top_chunks)
    answer = call_llm(context_str, question)

    # Evidence only if answer is meaningful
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
# Reset Database
# -------------------------------------------------
@app.post("/reset")
def reset_db():
    cursor.execute("TRUNCATE TABLE chunks")
    conn.commit()
    return {"status": "Database cleared"}
