from datetime import datetime
from decimal import Decimal
from typing import Optional

from pydantic import BaseModel

from app.db.models.application import ApplicationStatus, RiskLevel


class ApplicationBase(BaseModel):
    applicant_id: int
    amount_requested: Decimal
    term_months: int
    income: Optional[Decimal] = None
    expenses: Optional[Decimal] = None
    product_type: str = "personal"


class ApplicationCreate(ApplicationBase):
    pass


class ApplicationRead(ApplicationBase):
    id: int
    status: ApplicationStatus
    risk_score: Optional[float]
    risk_level: Optional[RiskLevel]
    created_at: datetime
    updated_at: Optional[datetime]

    class Config:
        orm_mode = True


class ApplicationStatusUpdate(BaseModel):
    status: ApplicationStatus
    comment: Optional[str] = None

