from enum import Enum

from sqlalchemy import Column, DateTime, Enum as SQLEnum, ForeignKey, Integer, String, Text, func

from app.db.base import Base


class DocumentType(str, Enum):
    id_front = "ID_FRONT"
    id_back = "ID_BACK"
    payslip = "PAYSLIP"
    bank_statement = "BANK_STATEMENT"
    other = "OTHER"


class OCRStatus(str, Enum):
    pending = "pending"
    processed = "processed"
    failed = "failed"


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    application_id = Column(Integer, ForeignKey("applications.id"), nullable=False)
    doc_type = Column(SQLEnum(DocumentType, name="document_type"), nullable=False)
    file_path = Column(String(255), nullable=False)
    uploaded_at = Column(DateTime(timezone=True), server_default=func.now())
    ocr_status = Column(SQLEnum(OCRStatus, name="ocr_status"), default=OCRStatus.pending)
    ocr_summary = Column(Text, nullable=True)

