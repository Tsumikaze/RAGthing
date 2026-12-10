"""Talk to the models through the LiteLLM gateway.

LiteLLM speaks the OpenAI API, so we can use the normal `openai` package.
If the backend changes (Ollama -> vLLM -> a cloud model), only
litellm/config.yaml changes, not this file.
"""

from openai import OpenAI

from .config import settings

_client: OpenAI | None = None


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(base_url=f"{settings.litellm_url}/v1", api_key=settings.litellm_key)
    return _client


def embed(texts: list[str]) -> list[list[float]]:
    """Turn texts into vectors (one vector per text)."""
    response = client().embeddings.create(model=settings.embed_model, input=texts)
    return [item.embedding for item in response.data]


def chat(system: str, user: str) -> str:
    response = client().chat.completions.create(
        model=settings.chat_model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.1,  # low: we want facts from the context, not creativity
    )
    return response.choices[0].message.content or ""
