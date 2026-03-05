from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Json


class RuleBase(BaseModel):
    name: str
    description: Optional[str] = None
    condition_json: Json
    action: str  # approve, reject, review
    active: bool = True


class RuleCreate(RuleBase):
    pass


class RuleUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    condition_json: Optional[Json] = None
    action: Optional[str] = None
    active: Optional[bool] = None


class RuleRead(RuleBase):
    id: int
    created_at: datetime

    class Config:
        orm_mode = True

