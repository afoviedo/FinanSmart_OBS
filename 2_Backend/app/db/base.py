from sqlalchemy.orm import declarative_base

Base = declarative_base()

# Import models so Alembic/Base are aware of them for metadata creation
from app.db import models as _models  # noqa: E402,F401

