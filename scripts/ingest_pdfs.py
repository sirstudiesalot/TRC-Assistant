#!/usr/bin/env python3
"""Bulk-ingest all PDFs and MD files in data/raw_pdfs/ into the vector store."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.services.pdf_loader import PDFProcessor  # noqa: E402
from app.services.md_loader import MDProcessor  # noqa: E402


def find_files() -> tuple[list[Path], list[Path]]:
    """Find PDF and MD files in multiple possible locations."""
    settings = get_settings()
    possible_dirs = [
        Path(settings.raw_pdf_dir),
        Path.cwd() / "data" / "raw_pdfs",
        Path(__file__).parent.parent / "data" / "raw_pdfs",
        Path(__file__).parent / "data" / "raw_pdfs",
    ]

    all_pdfs = []
    all_mds = []

    for dir_path in possible_dirs:
        if dir_path.exists():
            print(f"Checking: {dir_path.resolve()}")

            # Find PDFs
            pdfs = list(dir_path.glob("*.pdf")) + list(dir_path.glob("*.PDF"))
            if pdfs:
                print(f"  Found {len(pdfs)} PDF(s)")
                all_pdfs.extend(pdfs)

            # Find MD files
            mds = list(dir_path.glob("*.md")) + list(dir_path.glob("*.MD")) + list(dir_path.glob("*.markdown"))
            if mds:
                print(f"  Found {len(mds)} Markdown file(s)")
                all_mds.extend(mds)
        else:
            print(f"Directory doesn't exist: {dir_path}")

    return sorted(set(all_pdfs)), sorted(set(all_mds))  # Remove duplicates


def main() -> None:
    setup_logging()

    # Print current working directory
    print(f"Current working directory: {Path.cwd()}")
    print(f"Script location: {Path(__file__).resolve()}")

    pdfs, mds = find_files()

    if not pdfs and not mds:
        print(f"No PDFs or MD files found. Please place files in data/raw_pdfs/")
        print(f"Or specify the correct path in your config.")
        return

    processor_pdf = PDFProcessor()
    processor_md = MDProcessor()

    total = 0

    # Process PDFs
    if pdfs:
        print(f"\nFound {len(pdfs)} PDF(s). Ingesting...")
        for pdf in pdfs:
            chunks = processor_pdf.ingest_file(pdf)
            total += chunks
            print(f"  ✓ {pdf.name}: {chunks} chunks")

    # Process Markdown files
    if mds:
        print(f"\nFound {len(mds)} Markdown file(s). Ingesting...")
        for md in mds:
            chunks = processor_md.ingest_file(md)
            total += chunks
            print(f"  ✓ {md.name}: {chunks} chunks")

    print(f"\nDone. Total chunks ingested: {total}")


if __name__ == "__main__":
    main()