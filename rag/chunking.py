"""Split long text into overlapping chunks.

Why chunk at all? An embedding describes the meaning of a piece of text as one
vector. A whole manual in one vector is too blurry to search; a few paragraphs
are specific enough to match a question.

Why overlap? If an answer sits right on the border between two chunks, the
overlap makes sure at least one chunk contains it completely.

Strategy: split on paragraphs (blank lines) first, then pack paragraphs into
chunks of up to `size` characters. A single paragraph that is longer than
`size` gets cut into pieces. Each new chunk starts with the last `overlap`
characters of the previous one.
"""


def _split_long(text: str, size: int) -> list[str]:
    """Cut one oversized paragraph into pieces, preferring sentence ends."""
    pieces = []
    while len(text) > size:
        cut = text.rfind(". ", 0, size)
        cut = cut + 1 if cut > size // 2 else size  # no good sentence end: hard cut
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        pieces.append(text)
    return pieces


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be between 0 and size - 1")

    paragraphs = []
    for para in text.split("\n\n"):
        para = " ".join(para.split())  # normalise whitespace
        if para:
            # leave room for the overlap tail and the "\n\n" separator
            paragraphs.extend(_split_long(para, max(1, size - overlap - 2)))

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= size:
            current = candidate
            continue
        chunks.append(current)
        tail = current[-overlap:] if overlap else ""
        current = f"{tail}\n\n{para}" if tail else para
    if current:
        chunks.append(current)
    return chunks
