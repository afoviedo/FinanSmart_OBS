from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.db import models
from app.db.session import get_db
from app.schemas.public import ApplicationRequestCreate, ApplicationRequestRead
from app.schemas.scoring import ScoringRequest
from app.services.scoring import calculate_risk

router = APIRouter(prefix="/public", tags=["public"])


@router.post(
    "/applications",
    response_model=ApplicationRequestRead,
    status_code=status.HTTP_201_CREATED,
)
def submit_application_request(
    payload: ApplicationRequestCreate,
    db: Session = Depends(get_db),
) -> models.application_request.ApplicationRequest:
    scoring_payload = ScoringRequest(
        amount_requested=float(payload.amount_requested),
        term_months=payload.term_months,
        income=float(payload.annual_income),
        expenses=float(payload.declared_expenses),
        product_type="personal",
    )
    scoring_result = calculate_risk(scoring_payload)

    record = models.application_request.ApplicationRequest(
        **payload.dict(),
        risk_score=scoring_result.risk_score,
        risk_level=scoring_result.risk_level,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record

