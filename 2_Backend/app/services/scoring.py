from app.schemas.scoring import ScoringRequest, ScoringResponse


def calculate_risk(payload: ScoringRequest) -> ScoringResponse:
    """Placeholder scoring logic. Replace with real ML model later."""
    affordability = (payload.income - payload.expenses) / max(payload.amount_requested, 1)
    base_score = max(300, min(850, 650 + affordability * 100))
    if base_score >= 720:
        level = "low"
    elif base_score >= 640:
        level = "medium"
    else:
        level = "high"
    return ScoringResponse(risk_score=round(base_score, 2), risk_level=level)

