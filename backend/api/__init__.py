"""FastAPI router exports."""

from backend.api.deps import AppContainer, JobStreamManager, get_container
from backend.api.routes_chats import router as chats_router
from backend.api.routes_generate import router as generate_router
from backend.api.routes_series import router as series_router
from backend.api.routes_system import router as system_router

__all__ = [
    "AppContainer",
    "JobStreamManager",
    "chats_router",
    "generate_router",
    "get_container",
    "series_router",
    "system_router",
]
