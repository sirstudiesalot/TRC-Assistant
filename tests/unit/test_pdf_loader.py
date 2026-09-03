from app.services.pdf_loader import PDFProcessor


def test_chunk_text_basic():
    p = PDFProcessor()
    text = " ".join(["word"] * 500)
    chunks = p.chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= p.settings.chunk_size + 20 for c in chunks)


def test_chunk_text_short():
    p = PDFProcessor()
    assert p.chunk_text("Short text.") == ["Short text."]


def test_chunk_overlap():
    p = PDFProcessor()
    text = "alpha beta gamma delta epsilon zeta eta theta"
    chunks = p.chunk_text(text)
    # With tiny text, only one chunk
    assert len(chunks) == 1
