from fastapi import FastAPI, UploadFile, File
import json

from db import conn, cursor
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

    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        cursor.execute(
            "INSERT INTO chunks (document, chunk_id, text, embedding) VALUES (%s, %s, %s, %s)",
            (file.filename, i, chunk, json.dumps(emb.tolist()))
        )

    conn.commit()
    return {"chunks_ingested": len(chunks)}

@app.post("/ask")
def ask(question: str):
    top_chunks = retrieve_top_chunks(question)

    if not top_chunks:
        return {"answer": "I don't know based on the provided context"}

    context_str = build_context_string(top_chunks)
    answer = call_llm(context_str, question)

    return {
        "question": question,
        "answer": answer,
        "evidence": [
            {"document": d, "chunk_id": cid, "text": t}
            for _, d, cid, t in top_chunks
        ]
    }
