from enum import Enum
from sqlalchemy import Column, DateTime, Enum as SQLEnum, Integer, String, func

from app.db.base import Base


class UserRole(str, Enum):
    admin = "admin"
    analyst = "analyst"
    agent = "agent"


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(SQLEnum(UserRole, name="user_role"), nullable=False, default=UserRole.agent)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

