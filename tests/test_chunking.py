import pytest

from rag.chunking import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("Hallo Welt.", size=100, overlap=10) == ["Hallo Welt."]


def test_empty_text_gives_no_chunks():
    assert chunk_text("  \n\n  ", size=100, overlap=10) == []


def test_chunks_respect_size_limit():
    text = "\n\n".join(f"Absatz {i}. " + "Wort " * 40 for i in range(30))
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_long_paragraph_without_breaks_is_split():
    chunks = chunk_text("x" * 2000, size=500, overlap=100)
    assert all(len(c) <= 500 for c in chunks)
    assert sum(c.count("x") for c in chunks) >= 2000  # nothing lost


def test_overlap_repeats_end_of_previous_chunk():
    text = "\n\n".join(f"Satz Nummer {i} steht hier." for i in range(50))
    chunks = chunk_text(text, size=200, overlap=40)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.startswith(prev[-40:])


def test_no_paragraph_is_lost():
    paras = [f"Eindeutiger Absatz {i}." for i in range(40)]
    joined = "\n".join(chunk_text("\n\n".join(paras), size=150, overlap=30))
    assert all(p in joined for p in paras)


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_settings_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", size=size, overlap=overlap)
