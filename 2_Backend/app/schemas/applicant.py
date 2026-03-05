from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, EmailStr


class ApplicantBase(BaseModel):
    full_name: str
    document_id: str
    document_type: str
    birth_date: Optional[date] = None
    phone: Optional[str] = None
    email: Optional[EmailStr] = None


class ApplicantCreate(ApplicantBase):
    pass


class ApplicantRead(ApplicantBase):
    id: int
    created_at: datetime

    class Config:
        orm_mode = True

