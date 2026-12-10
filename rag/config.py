"""Settings for the RAG pipeline.

Everything comes from the same .env file that docker compose uses, so there is
only one place to configure secrets. Values can be overridden with environment
variables (handy for tests).
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the repository root (one folder above this file).
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@dataclass(frozen=True)
class Settings:
    # LiteLLM gateway: our code only knows the friendly model names.
    litellm_url: str = os.getenv("LITELLM_URL", "http://localhost:4000")
    litellm_key: str = os.getenv("LITELLM_MASTER_KEY", "")
    chat_model: str = os.getenv("RAG_CHAT_MODEL", "local-chat")
    embed_model: str = os.getenv("RAG_EMBED_MODEL", "local-embed")
    # nomic-embed-text produces vectors with 768 numbers.
    embed_dim: int = int(os.getenv("RAG_EMBED_DIM", "768"))

    # Postgres: the "rag" database created by db/init/01-rag.sql.
    database_url: str = os.getenv(
        "RAG_DATABASE_URL",
        "postgresql://{user}:{pw}@localhost:5432/rag".format(
            user=os.getenv("POSTGRES_USER", "rag"),
            pw=os.getenv("POSTGRES_PASSWORD", ""),
        ),
    )

    # Chunking: size and overlap in characters.
    chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))

    # How many chunks we hand to the model per question.
    top_k: int = int(os.getenv("RAG_TOP_K", "4"))


settings = Settings()
