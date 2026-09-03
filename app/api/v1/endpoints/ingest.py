import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, Request, UploadFile, File
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.api.v1.schemas.ingest import IngestResponse
from app.config import get_settings
from app.core.security import require_api_key
from app.services.pdf_loader import PDFProcessor

router = APIRouter(tags=["ingest"])
limiter = Limiter(key_func=get_remote_address)


@router.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
@limiter.limit("5/minute")
async def ingest_pdf(request: Request, file: UploadFile = File(...)):
    settings = get_settings()
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return IngestResponse(status="error", filename=file.filename or "", chunks_added=0,
                              message="Only PDF files are accepted.")

    dest = Path(settings.raw_pdf_dir) / f"{uuid.uuid4().hex}_{file.filename}"
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    processor = PDFProcessor()
    chunks_added = processor.ingest_file(dest)

    return IngestResponse(status="ok", filename=file.filename,
                          chunks_added=chunks_added, message="Ingested successfully.")
