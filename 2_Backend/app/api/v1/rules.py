from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import require_roles
from app.db import models
from app.db.models.user import UserRole
from app.db.session import get_db
from app.schemas.rule import RuleCreate, RuleRead, RuleUpdate

router = APIRouter(prefix="/rules", tags=["rules"])


@router.get("", response_model=List[RuleRead])
def list_rules(db: Session = Depends(get_db)) -> List[models.rule.Rule]:
    return db.query(models.rule.Rule).order_by(models.rule.Rule.id).all()


@router.post(
    "",
    response_model=RuleRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_roles(UserRole.admin))],
)
def create_rule(rule_in: RuleCreate, db: Session = Depends(get_db)) -> models.rule.Rule:
    rule = models.rule.Rule(**rule_in.dict())
    db.add(rule)
    db.commit()
    db.refresh(rule)
    return rule


@router.patch(
    "/{rule_id}",
    response_model=RuleRead,
    dependencies=[Depends(require_roles(UserRole.admin))],
)
def update_rule(rule_id: int, rule_in: RuleUpdate, db: Session = Depends(get_db)) -> models.rule.Rule:
    rule = db.query(models.rule.Rule).filter(models.rule.Rule.id == rule_id).first()
    if not rule:
        raise HTTPException(status_code=404, detail="Rule not found")
    for field, value in rule_in.dict(exclude_unset=True).items():
        setattr(rule, field, value)
    db.commit()
    db.refresh(rule)
    return rule

