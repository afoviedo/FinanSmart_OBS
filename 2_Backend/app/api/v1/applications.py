from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.security import get_current_user, require_roles
from app.db import models
from app.db.models.application import ApplicationStatus
from app.db.models.user import User, UserRole
from app.db.session import get_db
from app.schemas.application import ApplicationCreate, ApplicationRead, ApplicationStatusUpdate

router = APIRouter(prefix="/applications", tags=["applications"], dependencies=[Depends(get_current_user)])


@router.post("", response_model=ApplicationRead, status_code=201)
def create_application(
    application_in: ApplicationCreate,
    db: Session = Depends(get_db),
) -> models.application.Application:
    applicant = (
        db.query(models.applicant.Applicant)
        .filter(models.applicant.Applicant.id == application_in.applicant_id)
        .first()
    )
    if not applicant:
        raise HTTPException(status_code=404, detail="Applicant not found")

    application = models.application.Application(**application_in.dict())
    db.add(application)
    db.commit()
    db.refresh(application)
    return application


@router.get("", response_model=List[ApplicationRead])
def list_applications(
    status_filter: Optional[ApplicationStatus] = Query(default=None),
    applicant_name: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> List[models.application.Application]:
    query = db.query(models.application.Application)
    if status_filter:
        query = query.filter(models.application.Application.status == status_filter)
    if applicant_name:
        query = query.join(models.applicant.Applicant).filter(
            models.applicant.Applicant.full_name.ilike(f"%{applicant_name}%")
        )
    return query.order_by(models.application.Application.created_at.desc()).all()


@router.get("/{application_id}", response_model=ApplicationRead)
def get_application(application_id: int, db: Session = Depends(get_db)) -> models.application.Application:
    application = (
        db.query(models.application.Application)
        .filter(models.application.Application.id == application_id)
        .first()
    )
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    return application


@router.patch(
    "/{application_id}/status",
    response_model=ApplicationRead,
    dependencies=[Depends(require_roles(UserRole.admin, UserRole.analyst))],
)
def update_status(
    application_id: int,
    status_in: ApplicationStatusUpdate,
    db: Session = Depends(get_db),
) -> models.application.Application:
    application = (
        db.query(models.application.Application)
        .filter(models.application.Application.id == application_id)
        .first()
    )
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")

    application.status = status_in.status
    # comment could be persisted in audit log/table; for ahora solo ignorado
    db.commit()
    db.refresh(application)
    return application

