"""KRONOS STUDIO FastAPI application entry point."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend import __version__
from backend.api import AppContainer, chats_router, generate_router, series_router, system_router
from backend.config import PROJECT_ROOT


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Build and wire the KRONOS STUDIO FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = container or AppContainer()
        try:
            yield
        finally:
            if container is None:
                await app.state.container.shutdown()

    app = FastAPI(
        title="KRONOS STUDIO",
        version=__version__,
        description="Local AI image generation and editing studio (LM Studio / Ollama + ComfyUI FLUX.1 Kontext).",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:8090",
            "http://localhost:8090",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(system_router)
    app.include_router(chats_router)
    app.include_router(generate_router)
    app.include_router(series_router)

    dist_dir = PROJECT_ROOT / "frontend" / "dist"
    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Endpoint API no encontrado.")
        index_html = dist_dir / "index.html"
        if not index_html.exists():
            raise HTTPException(
                status_code=503,
                detail="Frontend no compilado aún. Ejecuta `npm run build` en `frontend/`.",
            )
        if full_path:
            candidate = (dist_dir / full_path).resolve()
            if dist_dir.resolve() in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index_html)

    return app


app = create_app()
