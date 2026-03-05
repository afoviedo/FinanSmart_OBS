from datetime import datetime
from decimal import Decimal
from typing import Literal, Optional

from pydantic import BaseModel, EmailStr, Field, condecimal, conint

CountryCode = Literal["CRC", "ESV", "GUT", "HON", "NIC", "PAN"]
GenderOption = Literal["Femenino", "Masculino", "Otro"]
MaritalStatusOption = Literal["Soltero", "Casado", "Divorciado", "Viudo"]
EducationLevelOption = Literal["Primaria", "Secundaria", "Universidad", "Posgrado"]
HousingStatusOption = Literal["Propia", "Alquilada", "Familiar"]
EmploymentTypeOption = Literal["Permanente", "Temporal", "Independiente"]
DocumentTypeOption = Literal["DNI", "Pasaporte", "Licencia", "Otro"]


class ApplicationRequestBase(BaseModel):
    full_name: str = Field(..., max_length=255)
    email: EmailStr
    phone: str = Field(..., max_length=50)

    document_type: DocumentTypeOption
    document_id: str = Field(..., max_length=100)

    country_code: CountryCode
    gender: GenderOption
    marital_status: MaritalStatusOption
    education_level: EducationLevelOption

    dependents: conint(ge=0, le=10)
    residence_duration: conint(ge=0, le=60)
    housing_status: HousingStatusOption
    employment_tenure: conint(ge=0, le=60)
    employment_type: EmploymentTypeOption
    occupation: str = Field(..., max_length=100)

    annual_income: condecimal(gt=0, decimal_places=2)
    declared_expenses: condecimal(ge=0, decimal_places=2)

    amount_requested: condecimal(gt=0, decimal_places=2)
    term_months: conint(ge=6, le=84)

    notes: Optional[str] = Field(None, max_length=500)
    region_rating: Optional[conint(ge=1, le=5)] = None


class ApplicationRequestCreate(ApplicationRequestBase):
    pass


class ApplicationRequestRead(ApplicationRequestBase):
    id: int
    status: str
    submitted_at: datetime
    risk_score: Optional[float] = None
    risk_level: Optional[str] = None

    class Config:
        orm_mode = True

