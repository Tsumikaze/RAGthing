# ragthing: a local RAG system

> Work in progress. A fully local Retrieval-Augmented Generation (RAG) stack built from scratch to learn how production LLM systems fit together.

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

Requirements: Docker Desktop (WSL2), about 16 GB RAM for Docker, about 15 GB disk.

```powershell
copy .env.example .env      # then replace every "change-me"
docker compose up -d
docker compose logs -f ollama-pull   # first start downloads the models (~2.5 GB)
```

Then open http://localhost:3000 and create the first (admin) account.

## Roadmap

- [x] Phase 0: tooling (Docker, Git, Python)
- [ ] Phase 1: chat stack running locally
- [ ] Phase 2: try Open WebUI's built-in document RAG
- [ ] Phase 3: own RAG pipeline in Python (ingest → chunk → embed → pgvector → retrieve → answer with sources)
- [ ] Phase 4: evaluation set + experiments (chunk size, hybrid search, reranking)
- [ ] Phase 5: polish, tests, CI

## Design decisions

- **Ollama instead of vLLM:** the vLLM CPU image targets AVX-512 server CPUs; the dev machine (i7-12700K) only has AVX2. LiteLLM hides the difference, so switching to vLLM on a GPU server is a config change.
- **One Postgres for everything:** pgvector keeps the vector store in a database I already know how to operate, instead of adding a separate vector DB.
