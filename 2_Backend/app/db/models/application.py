from enum import Enum

from sqlalchemy import (
    Column,
    DateTime,
    Enum as SQLEnum,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    func,
)
from sqlalchemy.orm import relationship

from app.db.base import Base


class ApplicationStatus(str, Enum):
    pending = "pending"
    approved = "approved"
    rejected = "rejected"
    review = "review"


class RiskLevel(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class Application(Base):
    __tablename__ = "applications"

    id = Column(Integer, primary_key=True, index=True)
    applicant_id = Column(Integer, ForeignKey("applicants.id"), nullable=False)
    amount_requested = Column(Numeric(12, 2), nullable=False)
    term_months = Column(Integer, nullable=False)
    income = Column(Numeric(12, 2), nullable=True)
    expenses = Column(Numeric(12, 2), nullable=True)
    product_type = Column(String(50), nullable=False, default="personal")
    status = Column(SQLEnum(ApplicationStatus, name="application_status"), default=ApplicationStatus.pending)
    risk_score = Column(Float, nullable=True)
    risk_level = Column(SQLEnum(RiskLevel, name="risk_level"), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    applicant = relationship("Applicant", backref="applications")

