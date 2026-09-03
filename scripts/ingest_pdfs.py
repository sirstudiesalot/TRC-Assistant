#!/usr/bin/env python3
"""Bulk-ingest all PDFs in data/raw_pdfs/ into the vector store."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.services.pdf_loader import PDFProcessor  # noqa: E402


def find_pdfs() -> list[Path]:
    """Find PDFs in multiple possible locations."""
    settings = get_settings()
    possible_dirs = [
        Path(settings.raw_pdf_dir),
        Path.cwd() / "data" / "raw_pdfs",
        Path(__file__).parent.parent / "data" / "raw_pdfs",
        Path(__file__).parent / "data" / "raw_pdfs",
    ]

    all_pdfs = []
    for dir_path in possible_dirs:
        if dir_path.exists():
            print(f"Checking: {dir_path.resolve()}")
            # Check both .pdf and .PDF
            pdfs = list(dir_path.glob("*.pdf")) + list(dir_path.glob("*.PDF"))
            if pdfs:
                print(f"  Found {len(pdfs)} PDF(s)")
                all_pdfs.extend(pdfs)
        else:
            print(f"Directory doesn't exist: {dir_path}")

    return sorted(set(all_pdfs))  # Remove duplicates


def main() -> None:
    setup_logging()

    # Print current working directory
    print(f"Current working directory: {Path.cwd()}")
    print(f"Script location: {Path(__file__).resolve()}")

    pdfs = find_pdfs()

    if not pdfs:
        print(f"No PDFs found. Please place PDFs in data/raw_pdfs/")
        print(f"Or specify the correct path in your config.")
        return

    processor = PDFProcessor()
    print(f"\nFound {len(pdfs)} PDF(s). Ingesting...")
    total = 0
    for pdf in pdfs:
        chunks = processor.ingest_file(pdf)
        total += chunks
        print(f"  ✓ {pdf.name}: {chunks} chunks")
    print(f"Done. Total chunks ingested: {total}")


if __name__ == "__main__":
    main()