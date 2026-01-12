import json
import numpy as np
from db import cursor
from embeddings import embedding_model, cosine_similarity

def retrieve_top_chunks(question, k=3):
    q_embedding = embedding_model.encode(question)

    cursor.execute(
        "SELECT document, chunk_id, text, embedding FROM chunks"
    )

    results = []
    for doc, cid, text, emb_json in cursor.fetchall():
        emb = np.array(json.loads(emb_json))
        score = cosine_similarity(q_embedding, emb)
        results.append((score, doc, cid, text))

    results.sort(key=lambda x: x[0], reverse=True)
    return results[:k]
