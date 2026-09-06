"""Markdown file processor for RAG ingestion — FAQ-aware (per-question chunks)."""
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from app.services.pdf_loader import PDFProcessor
from app.services.vector_store import get_vector_store


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks, preferring Article boundaries.
    Used only as a fallback for non-FAQ markdown (no '#### ' headers present).
    """
    article_splits = re.split(r'(?=(?:Article|Art\.)\s+\d+)', text)

    chunks = []
    buffer = ""
    for part in article_splits:
        if len(buffer) + len(part) <= chunk_size:
            buffer += part
        else:
            if buffer.strip():
                chunks.append(buffer.strip())
            buffer = buffer[-overlap:] + part if chunks else part
            while len(buffer) > chunk_size:
                chunks.append(buffer[:chunk_size].strip())
                buffer = buffer[chunk_size - overlap:]
    if buffer.strip():
        chunks.append(buffer.strip())
    return [c for c in chunks if c]


class MDProcessor:
    """Process Markdown files and ingest into vector store.

    FAQ files (containing '#### question' headers) are parsed into one
    chunk per Q&A pair, with the QUESTION embedded (not the answer) to
    keep retrieval precise. Non-FAQ markdown falls back to paragraph/
    article-based chunking.
    """

    HEADER_RE = re.compile(r'^####[ \t]+(.+)$', re.MULTILINE)
    SOURCE_CITATION_RE = re.compile(r'\(Source:\s*(.+?)\)\s*$', re.MULTILINE)

    def __init__(self):
        self.store = get_vector_store()
        # Kept for the non-FAQ fallback path only
        self.pdf_processor = PDFProcessor()

    def read_md_file(self, file_path: Path) -> str:
        """Read and extract text from a Markdown file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return content

    def clean_markdown_inline(self, text: str) -> str:
        """Light cleanup for answer bodies — strip formatting noise, keep prose intact."""
        text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
        text = re.sub(r'`([^`]+)`', r'\1', text)
        text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
        text = re.sub(r'!\[[^\]]*\]\([^\)]+\)', '', text)
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'^-{3,}$', '', text, flags=re.MULTILINE)
        text = re.sub(r'^_{3,}$', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\*{3,}$', '', text, flags=re.MULTILINE)
        text = re.sub(r'\*\*([^\*]+)\*\*', r'\1', text)
        text = re.sub(r'\*([^\*]+)\*', r'\1', text)
        text = re.sub(r'__([^_]+)__', r'\1', text)
        text = re.sub(r'_([^_]+)_', r'\1', text)
        text = re.sub(r'^>\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\n\s*\n+', '\n\n', text)
        text = '\n'.join(line.strip() for line in text.split('\n') if line.strip())
        return text.strip()

    def clean_markdown(self, content: str) -> str:
        """Full cleanup for non-FAQ fallback path (also strips headers/list markers)."""
        content = self.clean_markdown_inline(content)
        content = re.sub(r'^#{1,6}\s+', '', content, flags=re.MULTILINE)
        content = re.sub(r'^[\*\-\+]\s+', '', content, flags=re.MULTILINE)
        content = re.sub(r'^\d+\.\s+', '', content, flags=re.MULTILINE)
        return content

    def extract_source_citation(self, answer: str) -> Tuple[str, Optional[str]]:
        """Pull a trailing '(Source: ...)' citation out of the answer, if present.

        Returns (answer_without_citation, citation_or_None). The citation is
        kept out of the LLM-facing answer text so responses can append it
        back in a deterministic format rather than depending on the LLM to
        reproduce article numbers correctly.
        """
        m = self.SOURCE_CITATION_RE.search(answer)
        if not m:
            return answer, None
        citation = m.group(1).strip()
        answer_without_citation = answer[:m.start()].strip()
        return answer_without_citation, citation

    def parse_qa_pairs(self, content: str, file_name: str) -> List[Dict[str, Any]]:
        """Split content precisely on '#### ' header lines; each becomes one Q&A chunk.

        Anchored per-line so a run of hashes longer than four (e.g. a stray
        '#####') does NOT get misdetected as a top-level question — the
        space/tab immediately after exactly four hashes is required.
        """
        matches = list(self.HEADER_RE.finditer(content))
        if not matches:
            return []

        chunks = []
        for i, m in enumerate(matches):
            question = m.group(1).strip()
            body_start = m.end()
            body_end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
            answer_raw = content[body_start:body_end].strip()

            answer_cleaned = self.clean_markdown_inline(answer_raw)
            answer, legal_citation = self.extract_source_citation(answer_cleaned)

            if not question or not answer:
                continue

            chunk_id = f"faq_{hashlib.sha1(f'{file_name}:{question}'.encode()).hexdigest()[:12]}"

            chunks.append({
                'id': chunk_id,
                'embed_text': question,   # what gets embedded — question only
                'text': answer,           # answer body — shown to LLM as context
                'metadata': {
                    'source': file_name,
                    'question': question,
                    'answer': answer,
                    'legal_citation': legal_citation,
                    'chunk_index': i,
                    'total_chunks': len(matches),
                    'chunk_type': 'faq_qa',
                }
            })
        return chunks

    def chunk_content(self, content: str, file_name: str) -> List[Dict[str, Any]]:
        """Chunk markdown content into documents with metadata.

        Tries FAQ Q&A parsing first ('#### ' headers). Only falls back to
        generic paragraph/article chunking if no such headers are found —
        this fallback should not silently fire on real FAQ files due to a
        parsing mismatch, so it's now a genuine "different file type" path,
        not a bug workaround.
        """
        qa_chunks = self.parse_qa_pairs(content, file_name)

        if qa_chunks:
            return [
                {
                    'text': c['embed_text'],  # embed the question, not the answer
                    'metadata': c['metadata'],
                    'id': c['id'],
                }
                for c in qa_chunks
            ]

        # Fallback: non-FAQ markdown, no '#### ' headers present
        cleaned = self.clean_markdown(content)
        text_chunks = self.pdf_processor.chunk_text(cleaned)

        return [
            {
                'text': chunk,
                'metadata': {
                    'source': file_name,
                    'chunk_index': i,
                    'total_chunks': len(text_chunks),
                    'chunk_type': 'text_chunk',
                },
                'id': f"{Path(file_name).stem}_chunk_{i}",
            }
            for i, chunk in enumerate(text_chunks)
        ]

    def ingest_file(self, file_path: Path) -> int:
        """Ingest a single markdown file into the vector store."""
        content = self.read_md_file(file_path)
        chunks = self.chunk_content(content, file_path.name)

        if not chunks:
            return 0

        docs = [c['text'] for c in chunks]
        metadatas = [c['metadata'] for c in chunks]
        ids = [c['id'] for c in chunks]

        self.store.add_documents(docs, metadatas, ids)
        return len(chunks)