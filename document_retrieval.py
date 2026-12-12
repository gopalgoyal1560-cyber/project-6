"""Layer 2: retrieval. Pinecone finds chunk IDs, Postgres supplies the text.

Usage: python retrieval.py "your question"
"""
import logging
import sys

from sentence_transformers import SentenceTransformer

import database as db

logger = logging.getLogger("logfiles/document_ingestion")

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

model = SentenceTransformer(EMBEDDING_MODEL_NAME)
index = db.get_pinecone_index()


def embed_query(query: str) -> list:
    return model.encode(QUERY_PREFIX + query).tolist()


def fetch_chunks(connection, chunk_ids: list) -> dict:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT c.id::text, c.text, c.chunk_index, c.page_start, c.page_end,
                   d.id::text, d.filename, d.title
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.id = ANY(%s::uuid[]) AND d.status = 'completed'
            """,
            (chunk_ids,),
        )
        columns = ["chunk_id", "text", "chunk_index", "page_start", "page_end",
                   "document_id", "filename", "title"]
        return {row[0]: dict(zip(columns, row)) for row in cursor.fetchall()}


def retrieve(query: str, top_k: int = 20, min_score: float = 0.0) -> list:
    if not query.strip():
        return []

    # Over-fetch, because duplicates and unfinished documents are dropped below
    response = index.query(vector=embed_query(query), top_k=20)
    matches = [m for m in response.matches if m.score >= min_score]
    if not matches:
        return []

    connection = db.get_connection()
    if connection is None:
        raise RuntimeError("Could not connect to Postgres")
    try:
        rows = fetch_chunks(connection, [m.id for m in matches])
    finally:
        db.close_connection(connection)

    results, seen_texts = [], set()
    for match in matches:  # keeps Pinecone's ranking order
        row = rows.get(match.id)
        if row is None or row["text"] in seen_texts:
            continue
        seen_texts.add(row["text"])
        row["score"] = match.score
        results.append(row)
        if len(results) == top_k:
            break

    logger.info(f"Retrieval done | matches={len(matches)} | returned={len(results)}")
    return results


def build_context(results: list) -> str:
    blocks = []
    for i, r in enumerate(results, 1):
        page = f", page {r['page_start']}" if r["page_start"] is not None else ""
        blocks.append(f"[{i}] Source: {r['filename']}{page}\n{r['text']}")
    return "\n\n".join(blocks)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    results = retrieve(question)
    if not results:
        print("No matching chunks found.")
    else:
        for r in results:
            print(f"{r['score']:.3f} | {r['filename']} | chunk {r['chunk_index']}")
        print("\n" + build_context(results))