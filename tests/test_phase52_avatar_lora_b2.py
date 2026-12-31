"""Phase 52 (Phase B2) tests: Per-avatar SDXL LoRA persistence, ComfyUI LoraLoader workflow injection,
Explicit policy gates, REST LoRA endpoints, and local LoRA discovery."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.deps import AppContainer
from backend.config import Settings
from backend.core.avatar_lora_pipeline import (
    TRAINING_ANGLE_RECIPES,
    detect_train_lora_command,
    list_local_lora_files,
)
from backend.core.avatar_studio_pipeline import (
    AvatarStudioConfig,
    validate_avatar_studio_policy,
)
from backend.db.database import Database
from backend.db.series_bible import SeriesBibleStore
from backend.image_engine.workflow_builder import FluxKontextWorkflowBuilder
from backend.llm.base import GenerationParams, PromptPlan
from backend.main import create_app


def test_sdxl_t2i_and_hires_inject_character_lora_node_cleanly() -> None:
    builder = FluxKontextWorkflowBuilder()

    # Without character LoRA -> no node "35"
    plan_plain = PromptPlan(
        mode="t2i",
        modality="image",
        profile_id="realism",
        image_engine="sdxl_checkpoint",
        checkpoint_name="test_sdxl.safetensors",
        positive_prompt="portrait of woman",
        negative_prompt="blurry",
        assistant_reply="ok",
        brain_provider="ollama",
        brain_model="stub",
        params=GenerationParams(width=896, height=1120, steps=24, guidance=5.5),
    )
    wf_plain = builder.build_sdxl_t2i(plan=plan_plain, checkpoint_name="test_sdxl.safetensors", enable_detailer=False)
    assert "35" not in wf_plain

    # With character LoRA + FaceDetailer -> node "35" LoraLoader feeds CLIP, PAG, and FaceDetailer WITH trigger word
    plan_lora = plan_plain.model_copy(
        update={
            "params": plan_plain.params.model_copy(
                update={
                    "character_lora_name": "kronos_avatar_camila_vega.safetensors",
                    "character_lora_trigger": "krnav_camila_vega",
                    "character_lora_strength": 0.9,
                    "pag_scale": 2.0,
                    "detailer_mode": "face",
                }
            )
        }
    )
    wf_lora = builder.build_sdxl_t2i(plan=plan_lora, checkpoint_name="test_sdxl.safetensors", enable_detailer=True)
    assert wf_lora["35"]["class_type"] == "LoraLoader"
    assert wf_lora["35"]["inputs"]["lora_name"] == "kronos_avatar_camila_vega.safetensors"
    assert wf_lora["35"]["inputs"]["strength_model"] == 0.9
    assert wf_lora["2"]["inputs"]["clip"] == ["35", 1]
    assert wf_lora["3"]["inputs"]["clip"] == ["35", 1]
    assert wf_lora["8"]["inputs"]["model"] == ["35", 0]
    assert wf_lora["24"]["inputs"]["clip"] == ["35", 1]
    assert wf_lora["24"]["inputs"]["text"].startswith("krnav_camila_vega,")

    # Hi-res polish path also wires Character LoRA into PAG + CLIP
    plan_hires = plan_lora.model_copy(
        update={"params": plan_lora.params.model_copy(update={"hires_polish": True})}
    )
    wf_hires = builder.build_sdxl_t2i(plan=plan_hires, checkpoint_name="test_sdxl.safetensors", enable_detailer=False)
    assert wf_hires["35"]["class_type"] == "LoraLoader"
    assert wf_hires["8"]["inputs"]["model"] == ["35", 0]
    assert wf_hires["2"]["inputs"]["clip"] == ["35", 1]


def test_series_bible_lora_persistence_and_explicit_policy(tmp_path: Path) -> None:
    db = Database(tmp_path / "kronos.db")
    db.initialize()
    bible = SeriesBibleStore(db, tmp_path / "data")

    src = tmp_path / "camila.png"
    Image.new("RGB", (128, 128), (226, 228, 232)).save(src)
    ent = bible.upsert_entity(name="Camila Vega", kind="character", source_image_path=src)
    assert ent.lora_filename == ""
    assert detect_train_lora_command("Entrena el LoRA de Camila Vega", [ent]) is ent
    assert detect_train_lora_command("Entrenar lora para Camila Vega", [ent]) is ent
    assert detect_train_lora_command("Foto de Camila Vega en la playa", [ent]) is None

    updated = bible.assign_lora_to_entity(
        ent.slug,
        lora_filename="kronos_avatar_camila_vega.safetensors",
        trigger_word="krnav_camila_vega",
        strength=0.9,
        checkpoint="adult_sdxl.safetensors",
    )
    assert updated.lora_filename == "kronos_avatar_camila_vega.safetensors"
    assert updated.lora_trigger_word == "krnav_camila_vega"
    assert updated.lora_strength == 0.9
    assert updated.lora_checkpoint == "adult_sdxl.safetensors"

    cfg_exp = AvatarStudioConfig(avatar_slug=ent.slug, content_level="explicito")
    # Allowed when fictional saved avatar has lora_ready=True and sdxl_ready=True
    validate_avatar_studio_policy(
        config=cfg_exp,
        user_prompt="Sesión artística en suite de hotel",
        input_asset=None,
        matched_entity=updated,
        lora_ready=True,
        sdxl_ready=True,
    )
    # Blocked when avatar has no LoRA yet
    with pytest.raises(ValueError, match="no tiene un LoRA"):
        validate_avatar_studio_policy(
            config=cfg_exp,
            user_prompt="Sesión artística",
            input_asset=None,
            matched_entity=ent,
            lora_ready=False,
            sdxl_ready=True,
        )
    # Still strictly blocks external real-person upload even with LoRA!
    with pytest.raises(ValueError, match="avatares ficticios"):
        validate_avatar_studio_policy(
            config=cfg_exp,
            user_prompt="Sesión artística",
            input_asset={"id": "u1", "role": "upload"},
            matched_entity=updated,
            lora_ready=True,
            sdxl_ready=True,
        )


def test_lora_rest_endpoints_and_local_lora_listing(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    (models_root / "checkpoints").mkdir(parents=True)
    (models_root / "loras").mkdir(parents=True)
    (models_root / "checkpoints" / "custom_sdxl.safetensors").write_bytes(b"0" * 64)
    (models_root / "loras" / "kronos_avatar_camila_vega.safetensors").write_bytes(b"0" * 64)
    (models_root / "loras" / "dmd2_sdxl_4step_lora_fp16.safetensors").write_bytes(b"0" * 64)

    settings = Settings(
        kronos_data_dir=tmp_path / "data",
        comfyui_root=tmp_path / "comfy",
        comfyui_models_root=models_root,
        sdxl_extra_checkpoints_dir=None,
    )
    loras = list_local_lora_files(settings)
    assert len(loras) == 1
    assert loras[0]["filename"] == "kronos_avatar_camila_vega.safetensors"
    assert loras[0]["is_kronos_avatar"] is True
    assert len(TRAINING_ANGLE_RECIPES) == 12

    # Autonomous SDXL checkpoint bridge: routes general requests to general SDXL and adult/explicit to adult SDXL
    (models_root / "checkpoints" / "lustifySDXLNSFW_v4.safetensors").write_bytes(b"0" * 64)
    assert settings.select_sdxl_checkpoint(prefer_adult=True) == "lustifySDXLNSFW_v4.safetensors"
    assert settings.select_sdxl_checkpoint(prefer_adult=False) == "custom_sdxl.safetensors"
    assert (
        settings.select_sdxl_checkpoint(prefer_adult=True, preferred_checkpoint="custom_sdxl.safetensors")
        == "custom_sdxl.safetensors"
    )
    from backend.core.avatar_studio_pipeline import resolve_avatar_sdxl_checkpoint

    # Even if an avatar's LoRA was trained earlier on a general checkpoint, Explicit mode upgrades automatically
    assert (
        resolve_avatar_sdxl_checkpoint(
            settings,
            content_level="explicito",
            requested_checkpoint="",
            entity_lora_checkpoint="custom_sdxl.safetensors",
        )
        == "lustifySDXLNSFW_v4.safetensors"
    )
    # Explicit user override is still honored
    assert (
        resolve_avatar_sdxl_checkpoint(
            settings,
            content_level="explicito",
            requested_checkpoint="custom_sdxl.safetensors",
            entity_lora_checkpoint="lustifySDXLNSFW_v4.safetensors",
        )
        == "custom_sdxl.safetensors"
    )
    from backend.core.avatar_studio_pipeline import detect_trained_avatar_shoot_request
    from backend.db.series_bible import SeriesEntity

    trained_ent = SeriesEntity(
        id="e-camila",
        name="Camila Vega",
        slug="camila_vega",
        kind="character",
        lora_filename="kronos_avatar_camila_vega.safetensors",
        lora_trigger_word="krnav_camila_vega",
        lora_strength=0.85,
    )
    auto_cfg = detect_trained_avatar_shoot_request(
        "Camila Vega de cuerpo completo en una playa tropical en bikini negro",
        [trained_ent],
        settings,
    )
    assert auto_cfg is not None
    assert auto_cfg.avatar_slug == "camila_vega"
    assert auto_cfg.content_level == "explicito"
    assert auto_cfg.aspect_ratio == "9:16"
    assert detect_trained_avatar_shoot_request("Una playa sin mencionar avatar", [trained_ent], settings) is None

    # Pre-LoRA studio avatar (e.g. Jessica saved via Estudio de Avatar) also auto-routes in Auto mode,
    # while non-avatar Chat Story cast (e.g. Teo) is never hijacked.
    jessica_ent = SeriesEntity(
        id="e-jessica",
        name="Jessica",
        slug="jessica",
        kind="character",
        voice_speaker_id="avatar_studio",
    )
    teo_ent = SeriesEntity(id="e-teo", name="Teo", slug="teo", kind="character")
    auto_j = detect_trained_avatar_shoot_request(
        "Foto de Jessica en un café elegante con vestido crema",
        [jessica_ent, teo_ent],
        settings,
    )
    assert auto_j is not None
    assert auto_j.avatar_slug == "jessica"
    assert auto_j.content_level == "leve"
    assert detect_trained_avatar_shoot_request("Foto de Teo en un parque", [jessica_ent, teo_ent], settings) is None

    container = AppContainer(settings=settings)
    app = create_app(container=container)
    with TestClient(app) as client:
        src = tmp_path / "camila.png"
        Image.new("RGB", (128, 128), (226, 228, 232)).save(src)
        ent = container.series_bible.upsert_entity(name="Camila Vega", kind="character", source_image_path=src)

        r_pre = client.get("/api/series/avatar-studio-presets")
        assert r_pre.status_code == 200
        pre = r_pre.json()
        assert "custom_sdxl.safetensors" in pre["sdxl_checkpoints"]
        assert any(lf["filename"] == "kronos_avatar_camila_vega.safetensors" for lf in pre["local_loras"])
        assert pre["lora_training"]["state"] == "idle"

        # Link local LoRA
        r_link = client.patch(
            f"/api/series/entities/{ent.slug}/lora",
            json={
                "lora_filename": "kronos_avatar_camila_vega.safetensors",
                "strength": 0.9,
                "checkpoint": "custom_sdxl.safetensors",
            },
        )
        assert r_link.status_code == 200
        ent_body = r_link.json()["entity"]
        assert ent_body["lora_ready"] is True
        assert ent_body["lora_trigger_word"] == "krnav_camila_vega"

        # Missing file returns 404
        r_bad = client.patch(
            f"/api/series/entities/{ent.slug}/lora",
            json={"lora_filename": "no_existe.safetensors"},
        )
        assert r_bad.status_code == 404

        # Status & cancel endpoints respond cleanly
        assert client.get("/api/series/lora-training/status").status_code == 200
        assert client.post("/api/series/lora-training/cancel").json()["cancelled"] is False


def test_lora_kohya_export_format_compatibility() -> None:
    """Ensure LoRA exporter emits ComfyUI-native Kohya keys (`lora_unet_*.lora_down/up.weight` + `.alpha`)."""
    import importlib.util

    worker_path = Path(__file__).resolve().parent.parent / "backend" / "image_engine" / "lora_trainer_worker.py"
    spec = importlib.util.spec_from_file_location("lora_trainer_worker_mod", worker_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape
            self.ndim = len(shape)

        def detach(self) -> _FakeTensor:
            return self

        def to(self, **_kwargs: object) -> _FakeTensor:
            return self

        def contiguous(self) -> _FakeTensor:
            return self

    # Verify both `.lora.down.weight` and `.lora_A.weight` with optional `unet.` / `base_model.model.` prefixes
    raw = {
        "unet.base_model.model.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k.lora.down.weight": _FakeTensor(
            (16, 640)
        ),
        "unet.base_model.model.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k.lora.up.weight": _FakeTensor(
            (640, 16)
        ),
        "up_blocks.0.attentions.2.transformer_blocks.0.attn2.to_out.0.lora_A.weight": _FakeTensor((16, 1280)),
        "up_blocks.0.attentions.2.transformer_blocks.0.attn2.to_out.0.lora_B.weight": _FakeTensor((1280, 16)),
    }
    try:
        out = mod.diffusers_unet_lora_to_kohya(raw, rank=16)
    except ModuleNotFoundError:
        pytest.skip("torch not installed in lightweight app venv")
    k1 = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_k"
    k2 = "lora_unet_up_blocks_0_attentions_2_transformer_blocks_0_attn2_to_out_0"
    assert f"{k1}.lora_down.weight" in out and f"{k1}.lora_up.weight" in out and f"{k1}.alpha" in out
    assert f"{k2}.lora_down.weight" in out and f"{k2}.lora_up.weight" in out and f"{k2}.alpha" in out
    assert not any(".lora.down." in k or "base_model" in k for k in out)


def test_avatar_identity_anchor_name_strip_and_detailer_preservation() -> None:
    """Ensure eye color, hair color, skin tone & ethnicity stay locked in SDXL+LoRA and FaceDetailer crops."""
    from backend.core.avatar_studio_pipeline import (
        extract_avatar_identity_anchor_en,
        strip_avatar_name_for_lora,
    )
    from backend.llm.agent_guard import build_detailer_region_prompts

    # Jessica: locks fair skin, golden blonde hair, crystal blue-green eyes — drops swimsuit!
    a_jessica = extract_avatar_identity_anchor_en(
        "Adult 24-year-old fair-skinned blonde woman with crystal blue-green eyes, "
        "long silky golden blonde hair, minimalist black one-piece swimsuit",
        gender="female",
    )
    assert "fair skin" in a_jessica
    assert "long golden blonde hair" in a_jessica
    assert "crystal blue-green eyes" in a_jessica
    assert "swimsuit" not in a_jessica

    # Sakura: locks Asian woman, light skin, blonde hair — drops marble floor!
    a_sakura = extract_avatar_identity_anchor_en(
        "young asian female with blonde hair and light skin, standing barefoot on white marble floor",
        gender="female",
    )
    assert "Asian woman" in a_sakura
    assert "blonde hair" in a_sakura
    assert "light skin" in a_sakura
    assert "marble" not in a_sakura

    # Raw name 'Sakura' stripped so CLIP dark-hair Japanese prior doesn't fight krnav_sakura
    stripped = strip_avatar_name_for_lora("Sakura, standing in a bright mall", "sakura", "krnav_sakura")
    assert "sakura" not in stripped.lower()
    assert "bright mall" in stripped.lower()

    # FaceDetailer regional prompt keeps eye color, hair color & skin tone!
    reg = build_detailer_region_prompts(
        positive_prompt=f"krnav_jessica, {a_jessica}, standing on beach at golden hour",
        profile_id="realism",
    )
    fp = reg["face_positive"].lower()
    assert "crystal blue-green eyes" in fp
    assert "long golden blonde hair" in fp
    assert "fair skin" in fp
