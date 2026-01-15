import numpy as np
from db import cursor
from embeddings import embedding_model, cosine_similarity


def retrieve_top_chunks(question, k=3):
    """
    Retrieve top-K most relevant chunks for a given question
    using cosine similarity over stored embeddings.
    """

    # 1️⃣ Generate embedding for the question
    q_embedding = embedding_model.encode(question)

    # 2️⃣ Fetch stored chunks from database
    cursor.execute(
        "SELECT document, chunk_id, text, embedding FROM chunks"
    )

    results = []

    # 3️⃣ Iterate through DB rows
    for doc, cid, text, emb_blob in cursor.fetchall():

        # Convert BLOB → NumPy vector (float32)
        chunk_embedding = np.frombuffer(emb_blob, dtype=np.float32)

        # Compute similarity
        score = cosine_similarity(q_embedding, chunk_embedding)

        results.append((score, doc, cid, text))

    # 4️⃣ Sort by similarity (highest first)
    results.sort(key=lambda x: x[0], reverse=True)

    # 5️⃣ Return top-K
    return results[:k]
