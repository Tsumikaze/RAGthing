"""Answer a question from the stored documents, with sources.

Usage (from the repository root):
    python -m rag.ask "Wie setze ich das Passwort zurück?"
    python -m rag.ask --show-chunks "..."   # also print the retrieved chunks
"""

import argparse

from . import db, llm
from .config import settings

SYSTEM_PROMPT = (
    "You answer questions using only the context below. "
    "Cite the sources you used in square brackets, e.g. [1]. "
    "If the context does not contain the answer, say that you don't know. "
    "Answer in the language of the question."
)


def build_prompt(question: str, hits: list[db.Hit]) -> str:
    context = "\n\n".join(f"[{i}] ({h.source})\n{h.content}" for i, h in enumerate(hits, 1))
    return f"Context:\n{context}\n\nQuestion: {question}"


def ask(question: str, k: int | None = None, embed=llm.embed, chat=llm.chat, conn=None):
    conn = conn or db.connect()
    query_vector = embed([question])[0]
    hits = db.search(conn, query_vector, k or settings.top_k)
    if not hits:
        return "No documents stored yet. Run `python -m rag.ingest <folder>` first.", []
    return chat(SYSTEM_PROMPT, build_prompt(question, hits)), hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about your documents.")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, help=f"chunks to retrieve (default {settings.top_k})")
    parser.add_argument("--show-chunks", action="store_true")
    args = parser.parse_args()

    answer, hits = ask(args.question, args.k)
    print(answer)
    if hits:
        print("\nSources:")
        for i, h in enumerate(hits, 1):
            print(f"  [{i}] {h.source} (chunk {h.chunk_index}, distance {h.distance:.3f})")
            if args.show_chunks:
                print("      " + h.content[:300].replace("\n", " ") + "...")


if __name__ == "__main__":
    main()
