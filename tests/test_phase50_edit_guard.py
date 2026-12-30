"""Phase 50 tests: edit guard (face-safe masks, pixel lock, implicit edit target, typo fixes)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from backend.core.profiles import get_profile
from backend.image_engine.edit_guard import (
    classify_edit_target,
    lock_unmasked_pixels,
    looks_like_image_edit_command,
    match_original_canvas,
)
from backend.llm.agent_guard import (
    analyze_prompt_intent,
    normalize_user_prompt,
    resolve_autonomous_route,
)
from backend.llm.prompt_translator import PromptTranslator


def test_typos_cenos_and_mantenen_are_normalized_not_fuzzed() -> None:
    text, _ = normalize_user_prompt("agregale ropa en los cenos y mantenen lo demas igual")
    low = text.lower()
    assert "senos" in low
    assert "mantén" in low
    assert "demás" in low
    # valid body words must survive fuzzy correction untouched
    kept, _ = normalize_user_prompt("agrégale una blusa en el pecho y el busto")
    assert "pecho" in kept and "busto" in kept


def test_dressing_nude_source_routes_to_flux_kontext_with_vision_not_sdxl() -> None:
    ollama_models = [
        {"id": "qwen3-vl:8b-instruct", "supports_vision": True, "size_bytes": 6_200_000_000},
        {"id": "huihui_ai/qwen3-abliterated:8b", "supports_vision": False, "size_bytes": 5_000_000_000},
    ]
    nude_source = "young asian female completely nude barefoot on white marble floor"

    for prompt in (
        "agregale ropa en los cenos y mantenen lo demas igual",
        "agregale una blusa manteniendo lo demas igual",
        "ponle un pantalon beige y deja el rostro igual",
    ):
        route = resolve_autonomous_route(
            user_prompt=prompt,
            has_input_image=True,
            input_is_video=False,
            has_mask=False,
            explicit_video_requested=False,
            ollama_models=ollama_models,
            lmstudio_models=[],
            preferred_ollama_model="qwen3-vl:8b-instruct",
            z_image_available=True,
            flux_available=True,
            sdxl_available=True,
            wan14b_available=False,
            wan5b_available=False,
            flux_turbo_available=True,
            quality_preset="fast",
            source_scene_prompt=nude_source,
        )
        assert route.image_engine == "flux_kontext", f"{prompt} routed to {route.image_engine}"
        assert route.brain_model == "qwen3-vl:8b-instruct"

    # Explicit undress edit still routes to unrestricted SDXL
    undress_route = resolve_autonomous_route(
        user_prompt="quítale la ropa, completamente desnuda",
        has_input_image=True,
        input_is_video=False,
        has_mask=False,
        explicit_video_requested=False,
        ollama_models=ollama_models,
        lmstudio_models=[],
        preferred_ollama_model="qwen3-vl:8b-instruct",
        z_image_available=True,
        flux_available=True,
        sdxl_available=True,
        wan14b_available=False,
        wan5b_available=False,
        quality_preset="fast",
    )
    assert undress_route.image_engine == "sdxl_checkpoint"


def test_kontext_garment_edit_disables_automask_while_feet_fix_keeps_it() -> None:
    tr = PromptTranslator()
    prof = get_profile("realism")

    intent_blouse = analyze_prompt_intent("agrégale una blusa manteniendo lo demás igual", mode="edit", has_mask=False)
    sys_blouse = tr.build_system_prompt(
        profile=prof,
        mode="edit",
        image_engine="flux_kontext",
        has_vision=True,
        is_full_body=False,
        posture="unknown",
        target_width=1024,
        target_height=1024,
        intent=intent_blouse,
        has_mask=False,
    )
    assert "edit_region_boxes" not in sys_blouse

    intent_feet = analyze_prompt_intent("corrige los dedos de los pies", mode="edit", has_mask=False)
    sys_feet = tr.build_system_prompt(
        profile=prof,
        mode="edit",
        image_engine="flux_kontext",
        has_vision=True,
        is_full_body=False,
        posture="unknown",
        target_width=1024,
        target_height=1024,
        intent=intent_feet,
        has_mask=False,
    )
    assert "edit_region_boxes" in sys_feet


def test_classify_edit_target_from_user_text() -> None:
    assert classify_edit_target("agrégale una blusa manteniendo lo demás igual") == "top"
    assert classify_edit_target("agrégale ropa en los senos") == "top"
    assert classify_edit_target("ponle un pantalón beige") == "bottom"
    assert classify_edit_target("ponle unos tacones") == "feet"
    assert classify_edit_target("ponle unos aretes dorados") == "accessory"
    assert classify_edit_target("cambia el color del cabello a rojo") == "head"
    assert classify_edit_target("hazlo más luminoso") == "other"


def test_implicit_edit_command_detection_is_strict() -> None:
    assert looks_like_image_edit_command("agrégale una blusa y mantén lo demás igual")
    assert looks_like_image_edit_command("agregale ropa una blusa y mantenen lo demas igual")
    assert looks_like_image_edit_command("quítale las gafas")
    assert not looks_like_image_edit_command("crea una imagen de una modelo en la playa")
    assert not looks_like_image_edit_command("genera una imagen donde agrega una blusa")
    assert not looks_like_image_edit_command("una mujer con blusa blanca en un parque")


def test_lock_unmasked_pixels_keeps_face_and_scenery_identical(tmp_path: Path) -> None:
    orig = Image.new("RGB", (200, 200), (10, 120, 200))
    for x in range(60, 140):
        for y in range(20, 60):
            orig.putpixel((x, y), (240, 200, 180))  # "face"
    out = Image.new("RGB", (200, 200), (250, 0, 0))  # edit model repainted EVERYTHING
    mask = Image.new("L", (200, 200), 0)
    for x in range(40, 160):
        for y in range(100, 180):
            mask.putpixel((x, y), 255)  # only the torso region may change
    op, rp, mp = tmp_path / "o.png", tmp_path / "r.png", tmp_path / "m.png"
    orig.save(op)
    out.save(rp)
    mask.save(mp)
    lock_unmasked_pixels(op, rp, mp)
    res = Image.open(rp).convert("RGB")
    assert res.getpixel((100, 40)) == (240, 200, 180)  # face untouched
    assert res.getpixel((5, 5)) == (10, 120, 200)  # scenery untouched
    assert res.getpixel((100, 140)) == (250, 0, 0)  # edited region updated


def test_match_original_canvas_restores_size_without_cropping(tmp_path: Path) -> None:
    op, rp = tmp_path / "o.png", tmp_path / "r.png"
    Image.new("RGB", (832, 1216), (1, 2, 3)).save(op)
    Image.new("RGB", (816, 1232), (1, 2, 3)).save(rp)
    assert match_original_canvas(op, rp) is True
    assert Image.open(rp).size == (832, 1216)
    # wildly different aspect is never forced
    Image.new("RGB", (1024, 1024), (1, 2, 3)).save(rp)
    assert match_original_canvas(op, rp) is False
    assert Image.open(rp).size == (1024, 1024)
