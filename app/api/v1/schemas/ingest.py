from pydantic import BaseModel


class IngestResponse(BaseModel):
    status: str
    filename: str
    chunks_added: int
    message: str
