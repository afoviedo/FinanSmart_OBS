from datetime import datetime
from typing import Optional

from pydantic import BaseModel

from app.db.models.document import DocumentType, OCRStatus


class DocumentBase(BaseModel):
    application_id: int
    doc_type: DocumentType
    file_path: str


class DocumentCreate(DocumentBase):
    pass


class DocumentRead(DocumentBase):
    id: int
    uploaded_at: datetime
    ocr_status: OCRStatus
    ocr_summary: Optional[str]

    class Config:
        orm_mode = True

