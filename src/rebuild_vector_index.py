# -*- coding: utf-8 -*-
"""One-time rebuild of the `documents` vector index.

Run this after switching EMBEDDING_PROVIDER (e.g. from the local HuggingFace
model to IDUN-hosted Qwen/Qwen3-Embedding-8B). It drops the old index,
removes the old embedding vectors, re-embeds every Document chunk with the
currently configured model, and recreates the index with the probed
dimension. The graph itself (nodes and relationships) is untouched, so no
PDF re-processing or OpenAI extraction calls are needed.

Usage:
    python src/rebuild_vector_index.py
"""

from utils.neo4j_connection import (
    graph,
    embedding_model,
    create_vector_index,
    update_vector_index,
    load_vector_index,
)

INDEX_NAME = "documents"


def main():
    print(f"Rebuilding vector index '{INDEX_NAME}' with "
          f"{type(embedding_model).__name__}...\n")

    print("1/4 Dropping old vector index...")
    graph.query(f"DROP INDEX {INDEX_NAME} IF EXISTS")

    print("2/4 Removing old embeddings...")
    result = graph.query("MATCH (n:Document) REMOVE n.embedding RETURN count(n) AS removed")
    print(f"    removed embeddings from {result[0]['removed']} Document nodes")

    print("3/4 Re-embedding all Document nodes (calls the /v1/embeddings endpoint)...")
    update_vector_index(INDEX_NAME)

    print("4/4 Recreating the index with the probed dimension...")
    create_vector_index(INDEX_NAME)

    # Verify: every chunk embedded, uniform dimension, retrieval works.
    counts = graph.query(
        "MATCH (n:Document) "
        "RETURN count(n) AS total, "
        "       count(n.embedding) AS embedded"
    )[0]
    dims = graph.query(
        "MATCH (n:Document) WHERE n.embedding IS NOT NULL "
        "RETURN DISTINCT size(n.embedding) AS dim"
    )
    print(f"\nVerification: {counts['embedded']}/{counts['total']} chunks embedded, "
          f"dimension(s): {[d['dim'] for d in dims]}")

    print("\nSmoke test: similarity_search('vacuum gripper robot maintenance', k=3)")
    vector_index = load_vector_index(INDEX_NAME)
    for doc in vector_index.similarity_search("vacuum gripper robot maintenance", k=3):
        print(f"  - {doc.metadata.get('source', '?')}: {doc.page_content[:80]!r}")

    print("\nDone.")


if __name__ == "__main__":
    main()
