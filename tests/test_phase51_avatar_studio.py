"""Phase 51 (Phase B1) tests: Estudio de Avatar (`avatar_studio`) policy guards, background-free
CPU cutout helper, presets endpoint, routing isolation (zero impact on standard image edits),
and avatar config parsing."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.deps import AppContainer
from backend.config import Settings, get_settings
from backend.core.avatar_studio_pipeline import (
    AvatarStudioConfig,
    detect_avatar_studio_auto_request,
    list_avatar_studio_presets,
    parse_avatar_studio_config,
    validate_avatar_studio_policy,
)
from backend.core.social_photo_pipeline import detect_social_photo_request
from backend.db.series_bible import detect_explicit_save_entity_command
from backend.image_engine.avatar_cutout import extract_avatar_cutout
from backend.llm.agent_guard import resolve_autonomous_route
from backend.llm.challenge_director import detect_viral_challenge_request
from backend.llm.chat_story_director import detect_chat_story_request
from backend.main import create_app


def test_avatar_studio_policy_blocks_uploads_minors_and_phase_b2_explicit() -> None:
    cfg_leve = AvatarStudioConfig(avatar_name="Camila Vega", content_level="leve")
    # Valid fictional adult request passes
    validate_avatar_studio_policy(
        config=cfg_leve,
        user_prompt="Mujer latina adulta de 26 años en la playa",
        input_asset=None,
    )

    # Uploaded external photo of a real person MUST be rejected
    with pytest.raises(ValueError, match="avatares ficticios"):
        validate_avatar_studio_policy(
            config=cfg_leve,
            user_prompt="En la playa",
            input_asset={"id": "a1", "role": "upload"},
        )

    # Any minor cue MUST be rejected
    with pytest.raises(ValueError, match="adultos"):
        validate_avatar_studio_policy(
            config=cfg_leve,
            user_prompt="Chica adolescente de 16 años en el parque",
            input_asset=None,
        )

    # Explicit level requires a saved fictional avatar with a trained/linked LoRA
    cfg_exp = AvatarStudioConfig(avatar_slug="camila_vega", content_level="explicito")
    with pytest.raises(ValueError, match="Entrenar LoRA"):
        validate_avatar_studio_policy(
            config=cfg_exp,
            user_prompt="Sesión explícita",
            input_asset=None,
            matched_entity=None,
            lora_ready=False,
            sdxl_ready=True,
        )


def test_avatar_studio_config_parsing_and_format_isolation() -> None:
    cfg = parse_avatar_studio_config(
        {
            "avatar_slug": "valeria_laurent",
            "content_level": "sugerente",
            "scene_es": "Terraza urbana de noche",
            "pose_es": "Sentada elegante",
            "outfit_es": "Vestido satinado vino",
            "aspect_ratio": "9:16",
        },
        "luz cálida",
    )
    assert cfg.avatar_slug == "valeria_laurent"
    assert cfg.content_level == "sugerente"
    assert cfg.aspect_ratio == "9:16"

    # Name & aspect ratio inferred cleanly from Spanish chat text when fields omitted
    cfg2 = parse_avatar_studio_config({}, "Crea un avatar llamado Camila Vega con vestido crema")
    assert cfg2.avatar_name == "Camila Vega"
    assert cfg2.aspect_ratio == "4:5"

    cfg3 = parse_avatar_studio_config(
        {},
        "Quiero crear un avatar con nombre Elena, mujer rubia de cuerpo completo en traje de baño negro",
    )
    assert cfg3.avatar_name == "Elena"
    assert cfg3.aspect_ratio == "9:16"

    # Auto chat trigger matches explicit avatar creation (with or without "sin fondo") without touching normal photos/edits
    from backend.core.avatar_studio_pipeline import is_explicit_new_avatar_creation

    assert detect_avatar_studio_auto_request("Crea un avatar sin fondo llamado Camila Vega") is True
    assert is_explicit_new_avatar_creation("Crea un avatar sin fondo llamado Camila Vega") is True
    assert detect_avatar_studio_auto_request("Quiero crear un avatar llamado Elena, rubia ojos verdes") is True
    assert is_explicit_new_avatar_creation("Quiero crear un avatar llamado Elena, rubia ojos verdes") is True
    assert detect_avatar_studio_auto_request("Crea un avatar con nombre Jessica de cuerpo completo") is True
    assert detect_avatar_studio_auto_request("Genera una modelo sin fondo llamada Sofia") is True
    # Reusing a past "Sesión Estudio de Avatar con Jessica: ..." prompt MUST NOT trigger brand-new avatar creation!
    assert (
        is_explicit_new_avatar_creation(
            "Sesión Estudio de Avatar con Jessica: Calle europea empedrada de día, De pie relajada mirando a cámara"
        )
        is False
    )
    assert detect_avatar_studio_auto_request("Crea una imagen de una mujer en la playa") is False
    assert detect_avatar_studio_auto_request("Agrégale una blusa manteniendo lo demás igual") is False

    # Chat save command now recognizes "avatar", "modelo", and "crea/quiero crear un avatar con nombre X" when an image is attached
    assert detect_explicit_save_entity_command("Guarda este avatar como Camila Vega") == ("character", "Camila Vega")
    assert detect_explicit_save_entity_command("Guarda esta modelo como Luna Solis") == ("character", "Luna Solis")
    assert detect_explicit_save_entity_command("crea un avatar con nombre jessica", has_input_image=True) == (
        "character",
        "jessica",
    )
    assert detect_explicit_save_entity_command("quiero crear un avatar llamado jessica", has_input_image=True) == (
        "character",
        "jessica",
    )
    assert detect_explicit_save_entity_command("crea un avatar con nombre jessica", has_input_image=False) is None

    # Other formats MUST NEVER hijack `creative_format="avatar_studio"`
    assert detect_social_photo_request("foto móvil de avatar", force_format="avatar_studio").enabled is False
    assert detect_chat_story_request("historia de chat whatsapp", force_format="avatar_studio").enabled is False
    assert detect_viral_challenge_request("reto viral 3 puertas", force_format="avatar_studio").enabled is False

    # Standard `image` edits remain 100% untouched
    route = resolve_autonomous_route(
        user_prompt="agrégale una blusa manteniendo lo demás igual",
        has_input_image=True,
        input_is_video=False,
        has_mask=False,
        explicit_video_requested=False,
        ollama_models=[{"id": "qwen3-vl:8b-instruct", "supports_vision": True, "size_bytes": 6_000_000_000}],
        lmstudio_models=[],
        preferred_ollama_model="qwen3-vl:8b-instruct",
        z_image_available=True,
        flux_available=True,
        sdxl_available=True,
        wan14b_available=False,
        wan5b_available=False,
        creative_format="auto",
    )
    assert route.modality == "image"
    assert route.image_engine == "flux_kontext"


def test_avatar_studio_presets_endpoint_and_entity_cutout_metadata(tmp_path: Path) -> None:
    presets = list_avatar_studio_presets()
    assert {lvl["id"] for lvl in presets["levels"]} == {"leve", "sugerente", "explicito"}
    assert len(presets["scenarios"]) >= 5
    assert len(presets["poses"]) >= 5
    assert len(presets["outfits_leve"]) >= 4
    assert len(presets["outfits_sugerente"]) >= 4

    settings = Settings(kronos_data_dir=tmp_path / "data")
    container = AppContainer(settings=settings)
    app = create_app(container=container)
    with TestClient(app) as client:
        r = client.get("/api/series/avatar-studio-presets")
        assert r.status_code == 200
        body = r.json()
        assert "levels" in body and "scenarios" in body

        # Create a character entity + simulated cutout PNG and confirm cutout download endpoint works
        src_img = tmp_path / "ref.png"
        Image.new("RGB", (128, 128), (226, 228, 232)).save(src_img)
        ent = container.series_bible.upsert_entity(
            name="Camila Vega",
            kind="character",
            source_image_path=src_img,
            voice_speaker_id="avatar_studio",
        )
        cutout_p = settings.data_path / "series_bible" / f"{ent.slug}_cutout.png"
        Image.new("RGBA", (128, 128), (255, 255, 255, 180)).save(cutout_p)

        r_list = client.get("/api/series/entities?kind=character")
        assert r_list.status_code == 200
        ent_row = r_list.json()["entities"][0]
        assert ent_row["has_cutout"] is True
        assert ent_row["cutout_url"] == f"/api/series/entities/{ent.slug}/cutout"

        r_cut = client.get(ent_row["cutout_url"])
        assert r_cut.status_code == 200
        assert r_cut.headers["content-type"] == "image/png"

        # 1-click Save Avatar from generated output asset works and blocks external uploads
        chat = container.repo.create_chat(title="Test", brain_provider="ollama", brain_model="qwen3-vl:8b-instruct")
        out_file = settings.data_path / "outputs" / "gen_jessica.png"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (128, 128), (220, 220, 220)).save(out_file)
        out_asset = container.repo.create_asset(
            chat_id=chat["id"],
            role="output",
            asset_type="image",
            file_path="outputs/gen_jessica.png",
            original_filename="gen_jessica.png",
            mime_type="image/png",
            width=128,
            height=128,
        )
        r_save = client.post(
            "/api/series/entities/from-asset",
            json={"asset_id": out_asset["id"], "name": "Jessica"},
        )
        assert r_save.status_code == 200
        assert r_save.json()["entity"]["slug"] == "jessica"

        up_asset = container.repo.create_asset(
            chat_id=chat["id"],
            role="upload",
            asset_type="image",
            file_path="outputs/gen_jessica.png",
            original_filename="real_person.png",
            mime_type="image/png",
            width=128,
            height=128,
        )
        r_block = client.post(
            "/api/series/entities/from-asset",
            json={"asset_id": up_asset["id"], "name": "RealPerson"},
        )
        assert r_block.status_code == 400


def test_real_cpu_avatar_cutout_worker_on_existing_portrait(tmp_path: Path) -> None:
    """Smoke-test MobileSAM + YOLO CPU cutout extraction if runtime venv & sample portrait exist."""
    s = get_settings()
    sample = Path("data/series_bible/valeria_laurent_ref.png")
    if not s.comfyui_python.exists() or not sample.exists():
        pytest.skip("Runtime venv or sample portrait not present")
    out_rgba = tmp_path / "cutout.png"
    out_neutral = tmp_path / "neutral.png"
    rep = asyncio.run(
        extract_avatar_cutout(
            settings=s,
            source_image_path=sample,
            out_cutout_rgba=out_rgba,
            out_neutral_rgb=out_neutral,
        )
    )
    assert rep.get("ok") is True
    assert rep.get("used_sam") is True
    assert rep.get("face_detected") is True
    assert out_rgba.exists() and out_neutral.exists()
    with Image.open(out_rgba) as im_a:
        assert im_a.mode == "RGBA"
    with Image.open(out_neutral) as im_n:
        assert im_n.mode == "RGB"
        # Top-left corner pixel must be flat neutral studio gray (#E2E4E8)
        assert im_n.getpixel((2, 2)) == (226, 228, 232)
