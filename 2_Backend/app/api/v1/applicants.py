from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db import models
from app.db.session import get_db
from app.schemas.applicant import ApplicantCreate, ApplicantRead

router = APIRouter(prefix="/applicants", tags=["applicants"], dependencies=[Depends(get_current_user)])


@router.post("", response_model=ApplicantRead, status_code=status.HTTP_201_CREATED)
def create_applicant(applicant_in: ApplicantCreate, db: Session = Depends(get_db)) -> models.applicant.Applicant:
    existing = (
        db.query(models.applicant.Applicant)
        .filter(models.applicant.Applicant.document_id == applicant_in.document_id)
        .first()
    )
    if existing:
        raise HTTPException(status_code=400, detail="Applicant with document already exists")
    applicant = models.applicant.Applicant(**applicant_in.dict())
    db.add(applicant)
    db.commit()
    db.refresh(applicant)
    return applicant


@router.get("/{applicant_id}", response_model=ApplicantRead)
def get_applicant(applicant_id: int, db: Session = Depends(get_db)) -> models.applicant.Applicant:
    applicant = db.query(models.applicant.Applicant).filter(models.applicant.Applicant.id == applicant_id).first()
    if not applicant:
        raise HTTPException(status_code=404, detail="Applicant not found")
    return applicant

