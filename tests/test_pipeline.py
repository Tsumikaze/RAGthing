"""End-to-end test: ingest -> pgvector -> retrieve -> prompt.

Needs a Postgres with pgvector. Set RAG_TEST_DATABASE_URL, e.g. with the
docker compose stack running:
    $env:RAG_TEST_DATABASE_URL="postgresql://rag:<password>@localhost:5432/rag_test"
The models are replaced by a fake embedder, so Ollama is not needed.
"""

import hashlib
import math
import os
import re

import pytest

from rag import ask, db, ingest

DIM = 64
URL = os.getenv("RAG_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="RAG_TEST_DATABASE_URL not set")


def fake_embed(texts):
    """Bag-of-words vector: texts sharing words end up close together."""
    vectors = []
    for text in texts:
        vec = [0.0] * DIM
        for word in re.findall(r"\w+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


@pytest.fixture
def conn():
    c = db.connect(URL)
    c.execute("DROP TABLE IF EXISTS chunks")
    db.create_schema(c, dim=DIM)
    yield c
    c.execute("DROP TABLE IF EXISTS chunks")
    c.close()


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "drucker.md").write_text(
        "Der Drucker im zweiten Stock braucht Toner vom Typ TN-2420.", encoding="utf-8"
    )
    (tmp_path / "vpn.txt").write_text(
        "Das VPN verbindet man mit dem WireGuard Client und dem Profil firma.conf.",
        encoding="utf-8",
    )
    (tmp_path / "bild.png").write_bytes(b"not a document")
    return tmp_path


def test_ingest_stores_chunks(conn, docs):
    assert ingest.ingest([str(docs)], embed=fake_embed, conn=conn) == 2
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 2


def test_reingest_replaces_instead_of_duplicating(conn, docs):
    ingest.ingest([str(docs)], embed=fake_embed, conn=conn)
    ingest.ingest([str(docs)], embed=fake_embed, conn=conn)
    assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 2


def test_search_finds_the_matching_document(conn, docs):
    ingest.ingest([str(docs)], embed=fake_embed, conn=conn)
    hits = db.search(conn, fake_embed(["Welchen Toner braucht der Drucker?"])[0], k=2)
    assert hits[0].source.endswith("drucker.md")
    assert hits[0].distance < hits[1].distance


def test_ask_passes_retrieved_context_to_the_model(conn, docs):
    ingest.ingest([str(docs)], embed=fake_embed, conn=conn)
    seen = {}

    def fake_chat(system, user):
        seen["prompt"] = user
        return "WireGuard [1]"

    answer, hits = ask.ask("Wie verbinde ich das VPN?", k=1, embed=fake_embed,
                           chat=fake_chat, conn=conn)
    assert answer == "WireGuard [1]"
    assert hits[0].source.endswith("vpn.txt")
    assert "firma.conf" in seen["prompt"]
    assert "Wie verbinde ich das VPN?" in seen["prompt"]


def test_ask_without_documents_says_so(conn):
    answer, hits = ask.ask("Hallo?", embed=fake_embed, chat=lambda s, u: "x", conn=conn)
    assert hits == [] and "ingest" in answer
