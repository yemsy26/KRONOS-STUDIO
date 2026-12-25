"""CRUD endpoints for persistent, nameable chat threads."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.api.deps import ContainerDep
from backend.core.profiles import PROFILES
from backend.image_engine import publishing
from backend.llm import AUTO_PROFILE_ID

router = APIRouter(prefix="/api/chats", tags=["chats"])


class CreateChatRequest(BaseModel):
    title: str = Field(default="Nuevo estudio", max_length=140)
    brain_provider: Literal["lmstudio", "ollama"] | None = None
    brain_model: str | None = None
    profile_id: str | None = None


class UpdateChatRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=140)
    brain_provider: Literal["lmstudio", "ollama"] | None = None
    brain_model: str | None = None
    profile_id: str | None = None
    is_archived: bool | None = None


def _attach_asset_urls(thread: dict[str, Any]) -> dict[str, Any]:
    def _decorate_asset(asset: dict[str, Any] | None) -> dict[str, Any] | None:
        if not asset:
            return None
        decorated = dict(asset)
        decorated["url"] = f"/api/assets/{asset['id']}/file"
        return decorated

    for msg in thread.get("messages", []):
        msg["input_asset"] = _decorate_asset(msg.get("input_asset"))
        gen = msg.get("generation")
        if gen:
            gen["input_asset"] = _decorate_asset(gen.get("input_asset"))
            gen["output_asset"] = _decorate_asset(gen.get("output_asset"))

    for gen in thread.get("generations", []):
        gen["input_asset"] = _decorate_asset(gen.get("input_asset"))
        gen["output_asset"] = _decorate_asset(gen.get("output_asset"))
    return thread


@router.get("")
async def list_chats(
    container: ContainerDep,
    q: Annotated[str, Query(max_length=120)] = "",
    include_archived: Annotated[bool, Query()] = False,
) -> dict[str, Any]:
    chats = container.repo.list_chats(include_archived=include_archived)
    needle = q.strip().lower()
    if needle:
        chats = [c for c in chats if needle in str(c.get("title", "")).lower()]
    return {"chats": chats}


@router.post("", status_code=201)
async def create_chat(
    payload: CreateChatRequest,
    container: ContainerDep,
) -> dict[str, Any]:
    provider = payload.brain_provider or container.settings.default_brain_provider
    profile_id = payload.profile_id or container.settings.default_profile_id
    if profile_id != AUTO_PROFILE_ID and profile_id not in PROFILES:
        raise HTTPException(status_code=422, detail=f"Perfil inválido: '{profile_id}'.")

    brain_model = (
        payload.brain_model
        if payload.brain_model is not None
        else (container.settings.lmstudio_default_model if provider == "lmstudio" else "")
    )
    chat = container.repo.create_chat(
        title=payload.title,
        brain_provider=provider,
        brain_model=brain_model,
        profile_id=profile_id,
    )
    return {"chat": chat}


@router.get("/{chat_id}")
async def get_chat_thread(
    chat_id: str,
    container: ContainerDep,
) -> dict[str, Any]:
    thread = container.repo.get_chat_thread(chat_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Chat no encontrado.")
    return _attach_asset_urls(thread)


@router.patch("/{chat_id}")
async def update_chat(
    chat_id: str,
    payload: UpdateChatRequest,
    container: ContainerDep,
) -> dict[str, Any]:
    if payload.profile_id is not None and payload.profile_id != AUTO_PROFILE_ID and payload.profile_id not in PROFILES:
        raise HTTPException(status_code=422, detail=f"Perfil inválido: '{payload.profile_id}'.")
    try:
        updated = container.repo.update_chat(
            chat_id,
            title=payload.title,
            brain_provider=payload.brain_provider,
            brain_model=payload.brain_model,
            profile_id=payload.profile_id,
            is_archived=payload.is_archived,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Chat no encontrado.")
    return {"chat": updated}


@router.delete("/{chat_id}")
async def delete_chat(
    chat_id: str,
    container: ContainerDep,
) -> dict[str, Any]:
    active = container.jobs.active_job
    if container.export_chat_id == chat_id:
        raise HTTPException(status_code=409, detail="Espera a que termine la exportación de este chat.")
    if active and active.chat_id == chat_id:
        raise HTTPException(
            status_code=409,
            detail="Cancela la generación activa de este chat antes de eliminarlo.",
        )

    if not container.repo.get_chat(chat_id):
        raise HTTPException(status_code=404, detail="Chat no encontrado.")

    # Collect disk files linked to this chat before cascade delete
    assets = container.repo.list_chat_assets(chat_id)
    file_paths = {a["file_path"] for a in assets}
    root = container.settings.data_path
    for asset in assets:
        for profile in publishing.PROFILES:
            path = publishing.export_path(root, asset, profile)
            if path.is_file():
                file_paths.add(str(path))

    deleted = container.repo.delete_chat(chat_id)
    if deleted:
        base_resolved = container.settings.data_path.resolve()
        for rel in file_paths:
            candidate = (base_resolved / rel).resolve()
            if base_resolved in candidate.parents and candidate.exists():
                try:
                    candidate.unlink()
                except OSError:
                    pass
    return {"deleted": deleted, "chat_id": chat_id}
