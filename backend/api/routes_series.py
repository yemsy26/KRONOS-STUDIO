"""Series Bible REST endpoints: list, inspect, preview, and delete persistent characters and sets."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from backend.api.deps import ContainerDep
from backend.db.series_bible import EntityKind, SeriesEntity

router = APIRouter(prefix="/api/series", tags=["series"])


def _serialize_entity(container: ContainerDep, ent: SeriesEntity) -> dict[str, Any]:
    ref_path = container.series_bible.resolve_path(ent.reference_image_path)
    loop_path = container.series_bible.resolve_path(ent.presenter_loop_path)
    data = ent.model_dump()
    data["image_url"] = f"/api/series/entities/{ent.slug}/image" if ref_path is not None else None
    data["has_presenter_loop"] = loop_path is not None
    return data


@router.get("/entities")
async def list_series_entities(
    container: ContainerDep,
    kind: Annotated[EntityKind | None, Query()] = None,
) -> dict[str, Any]:
    """List saved characters/presenters and sets reusable across episodes and chats."""
    items = container.series_bible.list_entities(kind=kind)
    return {
        "entities": [_serialize_entity(container, item) for item in items],
        "count": len(items),
    }


@router.get("/entities/{slug}/image")
async def get_series_entity_image(slug: str, container: ContainerDep) -> FileResponse:
    """Serve the saved reference portrait or set image for a Series Bible entity."""
    ent = container.series_bible.get_by_slug(slug)
    if ent is None:
        raise HTTPException(status_code=404, detail="Entidad no encontrada en la Biblia de Serie.")
    path = container.series_bible.resolve_path(ent.reference_image_path)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Imagen de referencia no encontrada en disco.")
    return FileResponse(path)


@router.delete("/entities/{slug}")
async def delete_series_entity(slug: str, container: ContainerDep) -> dict[str, Any]:
    """Delete a saved character/presenter or set and remove its cached reference assets."""
    deleted = container.series_bible.delete_entity(slug)
    if not deleted:
        raise HTTPException(status_code=404, detail="Entidad no encontrada en la Biblia de Serie.")
    return {"deleted": True, "slug": slug}
