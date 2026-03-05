# Backend FinanSmart S.A.

## Requisitos

- Python 3.11+
- PostgreSQL 13+

## Configuración rápida

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Crear un archivo `.env` en `backend/` con al menos:

```
DATABASE_URL=postgresql+psycopg2://postgres:postgres@localhost:5432/finansmart
JWT_SECRET_KEY=super-secret
JWT_ALGORITHM=HS256
```

## Migraciones

```bash
alembic revision --autogenerate -m "init"
alembic upgrade head
```

## Ejecutar API

```bash
uvicorn app.main:app --reload
```

La documentación se expone en `http://localhost:8000/docs`.

