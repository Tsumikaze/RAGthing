-- Runs once, the first time the Postgres volume is created.
-- LiteLLM uses the "litellm" database; our RAG data gets its own "rag" database.
CREATE DATABASE rag;

\connect rag
CREATE EXTENSION IF NOT EXISTS vector;
