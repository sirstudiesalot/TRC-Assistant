from pathlib import Path

from pypdf import PdfReader

from app.core.logging import get_logger
from app.config import get_settings
from app.services.vector_store import get_vector_store

logger = get_logger(__name__)

import re
class PDFProcessor:
    def __init__(self):
        self.settings = get_settings()
        self.store = get_vector_store()

    @staticmethod
    def extract_text(pdf_path: Path) -> list[tuple[int, str]]:
        """Return list of (page_number, text)."""
        reader = PdfReader(str(pdf_path))
        pages = []
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((i + 1, text))
        return pages

    def chunk_text(self, text: str) -> list[str]:
        size, overlap = self.settings.chunk_size, self.settings.chunk_overlap
        # Split preferentially at Article boundaries
        article_splits = re.split(r'(?=(?:Article|Art\.)\s+\d+)', text)

        chunks = []
        buffer = ""
        for part in article_splits:
            if len(buffer) + len(part) <= size:
                buffer += part
            else:
                if buffer.strip():
                    chunks.append(buffer.strip())
                buffer = buffer[-overlap:] + part if chunks else part
                while len(buffer) > size:
                    chunks.append(buffer[:size].strip())
                    buffer = buffer[size - overlap:]
        if buffer.strip():
            chunks.append(buffer.strip())
        return [c for c in chunks if c]

    def ingest_file(self, pdf_path: Path) -> int:
        total = 0
        docs, metadatas, ids = [], [], []
        for page_num, text in self.extract_text(pdf_path):
            for j, chunk in enumerate(self.chunk_text(text)):
                docs.append(chunk)
                metadatas.append({"source": pdf_path.name, "page": page_num})
                ids.append(f"{pdf_path.stem}_p{page_num}_c{j}")

        if docs:
            self.store.add_documents(docs, metadatas, ids)
            total = len(docs)
        logger.info("ingested_file", file=pdf_path.name, chunks=total)
        return total

    def ingest_directory(self) -> dict[str, int]:
        results = {}
        for pdf in Path(self.settings.raw_pdf_dir).glob("*.pdf"):
            results[pdf.name] = self.ingest_file(pdf)
        return results
