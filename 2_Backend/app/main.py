from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import auth, applicants, applications, public, rules, scoring, users
from app.core.config import settings
from app.db.base import Base
from app.db.session import engine


def get_application() -> FastAPI:
    app = FastAPI(
        title="FinanSmart S.A. Risk Platform",
        description="API para la plataforma de evaluación de riesgo FinanSmart S.A.",
        version="1.0.0",
        openapi_url="/api/v1/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    api_prefix = "/api/v1"
    app.include_router(auth.router, prefix=api_prefix)
    app.include_router(users.router, prefix=api_prefix)
    app.include_router(applicants.router, prefix=api_prefix)
    app.include_router(applications.router, prefix=api_prefix)
    app.include_router(public.router, prefix=api_prefix)
    app.include_router(scoring.router, prefix=api_prefix)
    app.include_router(rules.router, prefix=api_prefix)

    @app.on_event("startup")
    def _create_tables() -> None:
        Base.metadata.create_all(bind=engine)

    return app


app = get_application()

