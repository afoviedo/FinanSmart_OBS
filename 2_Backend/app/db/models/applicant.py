from sqlalchemy import Column, Date, DateTime, Integer, String, func

from app.db.base import Base


class Applicant(Base):
    __tablename__ = "applicants"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(255), nullable=False)
    document_id = Column(String(100), unique=True, nullable=False)
    document_type = Column(String(50), nullable=False)
    birth_date = Column(Date, nullable=True)
    phone = Column(String(50), nullable=True)
    email = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

