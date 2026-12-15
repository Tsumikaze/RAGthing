# local RAG system

> Work in progress. Local RAG stack built for practice.

## Architecture

```
            ┌──────────────┐
  Browser → │  Open WebUI  │ :3000 ──────────────┐
            └──────┬───────┘                     │ web search
                   │ OpenAI API                  ▼
            ┌──────▼───────┐              ┌─────────────┐
 Python  →  │   LiteLLM    │ :4000        │   SearXNG   │ :8081
 (my RAG)   │   gateway    │              └─────────────┘
            └──┬────────┬──┘
               │        │ admin data
        ┌──────▼──┐  ┌──▼────────────────────┐
        │ Ollama  │  │ Postgres + pgvector   │ :5432
        │ LLM +   │  │  db "litellm": gateway│
        │ embed   │  │  db "rag": vectors    │
        └─────────┘  └───────────────────────┘
```

| Service | Role |
|---|---|
| **Ollama** | Runs the chat model (`qwen2.5:3b`) and embedding model (`nomic-embed-text`) on the CPU |
| **LiteLLM** | OpenAI-compatible gateway, so code talks to `local-chat` / `local-embed` and the backend can be swapped |
| **Postgres + pgvector** | Gateway admin data and the vector store for document chunks |
| **SearXNG** | Self-hosted meta search engine for web search |
| **Open WebUI** | Chat frontend |

## Quick start

Requirements: Docker Desktop (WSL2), about 8 GB RAM for Docker, about 15 GB disk.

```powershell
copy .env.example .env      # then replace every "change-me"
docker compose up -d
docker compose logs -f ollama-pull   # first start downloads the models (~2.5 GB)
```

Then open http://localhost:3000 and create the first (admin) account.

## Roadmap

- [x] Phase 0: tooling (Docker, Git, Python)
- [x] Phase 1: chat stack running locally
- [ ] Phase 2: try Open WebUI's built-in document RAG
- [x] Phase 3: own RAG pipeline in Python (ingest → chunk → embed → pgvector → retrieve → answer with sources)
- [ ] Phase 4: evaluation set + experiments (chunk size, hybrid search, reranking)
- [ ] Phase 5: polish, tests, CI

## RAG pipeline (Phase 3)

Code lives in `rag/`. It talks to LiteLLM (`local-embed`, `local-chat`) and to the `rag` database, using the same `.env` as docker compose.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m rag.ingest data\private           # .txt, .md, .pdf (folder or files)
python -m rag.ask "Welchen Toner braucht der Drucker?"
python -m rag.ask --show-chunks "..."        # also show what was retrieved
```

| Step | File | What happens |
|---|---|---|
| Read | `rag/ingest.py` | Text from .txt/.md, PDF via pypdf |
| Chunk | `rag/chunking.py` | Paragraph-aware, 800 chars, 150 overlap (`RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`) |
| Embed | `rag/llm.py` | `local-embed` (nomic-embed-text, 768 dims) via LiteLLM |
| Store | `rag/db.py` | Table `chunks` in pgvector, HNSW index, cosine distance |
| Retrieve | `rag/db.py` | Top 4 closest chunks (`RAG_TOP_K`) |
| Answer | `rag/ask.py` | `local-chat` answers only from the context and cites sources as [1], [2] |

Tests: `pytest` runs the chunking tests; the end-to-end tests also run when `RAG_TEST_DATABASE_URL` points to a Postgres with pgvector (they use a fake embedder, no Ollama needed).

## Design decisions

- **Ollama instead of vLLM:** the vLLM CPU image targets AVX-512 server CPUs; the dev machine (i7-12700K) only has AVX2. LiteLLM hides the difference, so switching to vLLM on a GPU server is a config change.
- **One Postgres for everything:** pgvector keeps the vector store in a database I already know how to operate, instead of adding a separate vector DB.
- **Re-ingest replaces:** chunks are stored per source file; ingesting a file again deletes its old chunks first, so there are no duplicates.
- **`drop_params` in LiteLLM:** the openai client requests embeddings as `encoding_format="base64"`, which Ollama rejects. LiteLLM drops parameters a backend doesn't support, so the fix lives in the gateway config, not in the code.
- **Low temperature (0.1) for answers:** the model should repeat facts from the context, not be creative.
