from fastapi import APIRouter, Depends

from app.core.security import get_current_user
from app.schemas.scoring import ScoringRequest, ScoringResponse
from app.services.scoring import calculate_risk

router = APIRouter(prefix="/scoring", tags=["scoring"], dependencies=[Depends(get_current_user)])


@router.post("/calculate", response_model=ScoringResponse)
def scoring_endpoint(payload: ScoringRequest) -> ScoringResponse:
    return calculate_risk(payload)

