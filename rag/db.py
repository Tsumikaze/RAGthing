"""Store chunks with their vectors in Postgres (pgvector) and search them."""

from dataclasses import dataclass

import psycopg
from pgvector.psycopg import register_vector

from .config import settings


@dataclass
class Hit:
    source: str
    chunk_index: int
    content: str
    distance: float  # cosine distance: 0 = same meaning, 2 = opposite


def connect(url: str | None = None) -> psycopg.Connection:
    conn = psycopg.connect(url or settings.database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def create_schema(conn: psycopg.Connection, dim: int | None = None) -> None:
    dim = dim or settings.embed_dim
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id          bigserial PRIMARY KEY,
            source      text NOT NULL,          -- file the chunk came from
            chunk_index int  NOT NULL,          -- position inside that file
            content     text NOT NULL,
            embedding   vector({dim}) NOT NULL,
            UNIQUE (source, chunk_index)
        )
        """
    )
    # HNSW index: approximate nearest-neighbour search, fast even with many chunks.
    conn.execute(
        "CREATE INDEX IF NOT EXISTS chunks_embedding_idx "
        "ON chunks USING hnsw (embedding vector_cosine_ops)"
    )


def replace_source(conn, source: str, chunks: list[str], vectors) -> None:
    """Store all chunks of one file. Re-ingesting a file replaces its old chunks."""
    with conn.transaction():
        conn.execute("DELETE FROM chunks WHERE source = %s", (source,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (source, chunk_index, content, embedding) "
                "VALUES (%s, %s, %s, %s)",
                [(source, i, text, vec) for i, (text, vec) in enumerate(zip(chunks, vectors))],
            )


def search(conn, query_vector, k: int) -> list[Hit]:
    """Return the k chunks whose vectors are closest to the question's vector."""
    import numpy as np

    rows = conn.execute(
        "SELECT source, chunk_index, content, embedding <=> %s AS distance "
        "FROM chunks ORDER BY distance LIMIT %s",
        (np.array(query_vector), k),
    ).fetchall()
    return [Hit(*row) for row in rows]
