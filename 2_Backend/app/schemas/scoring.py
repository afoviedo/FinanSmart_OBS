from typing import Literal

from pydantic import BaseModel


class ScoringRequest(BaseModel):
    amount_requested: float
    term_months: int
    income: float
    expenses: float
    product_type: str = "personal"


class ScoringResponse(BaseModel):
    risk_score: float
    risk_level: Literal["low", "medium", "high"]

