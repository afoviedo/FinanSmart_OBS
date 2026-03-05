from enum import Enum

from sqlalchemy import (
    Column,
    DateTime,
    Enum as SQLEnum,
    Float,
    Integer,
    Numeric,
    String,
    func,
)

from app.db.base import Base


class PortalRequestStatus(str, Enum):
    submitted = "submitted"
    reviewing = "reviewing"
    contacted = "contacted"


class ApplicationRequest(Base):
    __tablename__ = "application_requests"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(255), nullable=False)
    email = Column(String(255), nullable=False)
    phone = Column(String(50), nullable=False)

    document_type = Column(String(50), nullable=False)
    document_id = Column(String(100), nullable=False)

    country_code = Column(String(10), nullable=False)
    gender = Column(String(50), nullable=False)
    marital_status = Column(String(50), nullable=False)
    education_level = Column(String(50), nullable=False)

    dependents = Column(Integer, nullable=False)
    residence_duration = Column(Integer, nullable=False)  # años
    housing_status = Column(String(50), nullable=False)
    employment_tenure = Column(Integer, nullable=False)  # años
    employment_type = Column(String(50), nullable=False)
    occupation = Column(String(100), nullable=False)

    annual_income = Column(Numeric(12, 2), nullable=False)
    declared_expenses = Column(Numeric(12, 2), nullable=False)

    amount_requested = Column(Numeric(12, 2), nullable=False)
    term_months = Column(Integer, nullable=False)

    risk_score = Column(Float, nullable=True)
    risk_level = Column(String(20), nullable=True)

    notes = Column(String(500), nullable=True)
    region_rating = Column(Integer, nullable=True)

    status = Column(
        SQLEnum(PortalRequestStatus, name="portal_request_status"),
        nullable=False,
        default=PortalRequestStatus.submitted,
    )
    submitted_at = Column(DateTime(timezone=True), server_default=func.now())

