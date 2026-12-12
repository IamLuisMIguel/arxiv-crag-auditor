from contextlib import asynccontextmanager

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from qdrant_client import AsyncQdrantClient

from src.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestiona el ciclo de vida de conexiones externas de la API."""
    settings = get_settings()
    app.state.qdrant = AsyncQdrantClient(url=settings.qdrant_url)
    yield
    await app.state.qdrant.close()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", tags=["System"])
    async def health_check() -> JSONResponse:
        """Verifica el estado de la API y la conectividad con Qdrant."""
        try:
            collections = await app.state.qdrant.get_collections()
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    "status": "healthy",
                    "environment": settings.app_env,
                    "qdrant": "connected",
                    "collections_count": len(collections.collections),
                },
            )
        except Exception as exc:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "status": "unhealthy",
                    "environment": settings.app_env,
                    "qdrant": "disconnected",
                    "detail": str(exc),
                },
            )

    return app


app = create_app()
