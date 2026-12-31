"""Phase B2 — Automated multi-angle dataset generation + local SDXL Character LoRA training.

Given a saved fictional adult avatar in `Biblia -> Elenco` (with a background-free neutral reference):
1. Generates 12 identity-locked multi-angle/multi-lighting synthetic training photos via FLUX.1 Kontext Dev
   (cached cleanly in `data/series_bible/datasets/<slug>/` so retries resume without repeating completed angles).
2. Releases ComfyUI VRAM completely and invokes `lora_trainer_worker.py` in an isolated GPU subprocess
   (`diffusers + peft + bitsandbytes AdamW8bit`, ~6.2 GB peak VRAM on RTX 4060 8 GB).
3. Writes `modelos_activos/loras/kronos_avatar_<slug>.safetensors` and binds
   `lora_filename`, `lora_trigger_word`, `lora_strength`, and `lora_checkpoint` on the avatar in SQLite.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import secrets
import time
import unicodedata
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from backend.config import Settings
from backend.core.avatar_studio_pipeline import extract_avatar_identity_anchor_en
from backend.db.series_bible import SeriesEntity
from backend.image_engine.avatar_cutout import extract_avatar_cutout
from backend.llm.base import GenerationParams, PromptPlan

if TYPE_CHECKING:
    from backend.api.deps import AppContainer

LORA_WORKER_PATH = Path(__file__).resolve().parent.parent / "image_engine" / "lora_trainer_worker.py"

# 12 curated training shots covering head-on, 3/4, profile, medium, full-body, and varied lighting
# so the trained SDXL LoRA locks facial identity & body proportions across ANY angle or pose!
TRAINING_ANGLE_RECIPES: tuple[tuple[str, str], ...] = (
    (
        "01_front_neutral",
        "front-facing head-and-shoulders studio portrait looking straight into the lens, calm relaxed neutral expression, soft diffused daylight, clean gray wall",
    ),
    (
        "02_three_quarter_left",
        "three-quarter left angle chest-up portrait, subtle confident gaze, natural window side lighting, warm neutral room backdrop",
    ),
    (
        "03_three_quarter_right",
        "three-quarter right angle chest-up portrait, soft natural smile, golden afternoon daylight, clean architectural background",
    ),
    (
        "04_profile_soft",
        "soft side-angle profile portrait showing jawline and cheek contour, warm indoor ambient light, minimal shallow depth-of-field background",
    ),
    (
        "05_closeup_natural",
        "tight natural close-up portrait showing realistic skin pores, eyes, and natural hair strands, overcast soft outdoor daylight",
    ),
    (
        "06_medium_casual",
        "waist-up medium shot wearing a fitted plain white t-shirt, standing relaxed indoors near bright window, authentic 35mm candid lighting",
    ),
    (
        "07_medium_dark_top",
        "waist-up medium shot wearing a fitted black sleeveless top, looking over shoulder slightly, warm evening apartment light",
    ),
    (
        "08_three_quarter_standing",
        "three-quarter body shot standing naturally in casual jeans and fitted top, modern minimalist loft interior, natural ambient light",
    ),
    (
        "09_seated_relaxed",
        "seated relaxed on a neutral linen sofa wearing casual homewear, soft diffused daylight from window, candid 50mm photography",
    ),
    (
        "10_full_body_front",
        "full-body front-facing standing photograph in simple fitted athletic wear, balanced natural daylight, clean light floor and wall",
    ),
    (
        "11_outdoor_golden",
        "medium portrait outdoors at golden hour sunset, warm sunlight rim on hair, relaxed genuine expression, softly blurred street backdrop",
    ),
    (
        "12_low_key_editorial",
        "editorial chest-up portrait in moody warm low-key evening lamp light, confident calm gaze, dark neutral background",
    ),
)


class LoraTrainingStatus(BaseModel):
    """Live status snapshot for a per-avatar SDXL LoRA training job."""

    job_id: str = ""
    avatar_slug: str = ""
    avatar_name: str = ""
    state: str = "idle"  # idle | preparing_dataset | training | saving | completed | failed | cancelled
    phase: str = ""
    dataset_done: int = 0
    dataset_total: int = len(TRAINING_ANGLE_RECIPES)
    step: int = 0
    total_steps: int = 280
    loss: float = 0.0
    eta_s: float = 0.0
    vram_peak_mb: float = 0.0
    checkpoint_name: str = ""
    lora_filename: str = ""
    trigger_word: str = ""
    message: str = ""
    error: str = ""
    started_at: float = 0.0


_TRAIN_LORA_VERB_RE = re.compile(
    r"\b(?:entrena(?:r)?|reentrena(?:r)?|re-?entrena(?:r)?|crea(?:r)?|genera(?:r)?|prepara(?:r)?)\b",
    re.IGNORECASE,
)
_TRAIN_LORA_NOUN_RE = re.compile(r"\blora\b", re.IGNORECASE)


def detect_train_lora_command(
    user_prompt: str,
    characters: list[SeriesEntity],
) -> SeriesEntity | None:
    """Detect explicit Auto chat commands like 'Entrena el LoRA de Camila Vega'."""
    raw = (user_prompt or "").strip()
    if not raw or len(raw) > 220:
        return None
    if not (_TRAIN_LORA_VERB_RE.search(raw) and _TRAIN_LORA_NOUN_RE.search(raw)):
        return None
    plain = "".join(
        ch for ch in unicodedata.normalize("NFD", raw.lower()) if not unicodedata.combining(ch)
    )
    padded = f" {plain} "
    # Match longest character name first so multi-word names win cleanly
    ordered = sorted(
        (c for c in characters if c.kind == "character" and c.reference_image_path),
        key=lambda c: len(c.name),
        reverse=True,
    )
    for ent in ordered:
        ent_plain = "".join(
            ch for ch in unicodedata.normalize("NFD", ent.name.lower()) if not unicodedata.combining(ch)
        ).strip()
        if len(ent_plain) >= 3 and re.search(rf"\b{re.escape(ent_plain)}\b", padded):
            return ent
    return None


def list_local_lora_files(settings: Settings) -> list[dict[str, Any]]:
    """List local `.safetensors` LoRA files in ComfyUI's `loras/` folder (excluding internal speed LoRAs)."""
    loras_dir = settings.comfyui_models_root / "loras"
    if not loras_dir.exists():
        return []
    internal_names = {
        str(getattr(settings, "flux_turbo_lora", "")).lower(),
        str(getattr(settings, "sdxl_fast_lora", "")).lower(),
        str(getattr(settings, "wan22_a14b_high_lora", "")).lower(),
        str(getattr(settings, "wan22_a14b_low_lora", "")).lower(),
    }
    out: list[dict[str, Any]] = []
    for p in sorted(loras_dir.glob("*.safetensors")):
        low = p.name.lower()
        if low in internal_names or low.startswith(("wan2.2_", "dmd2_", "flux1_turbo")):
            continue
        out.append(
            {
                "filename": p.name,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
                "is_kronos_avatar": p.name.startswith("kronos_avatar_"),
            }
        )
    return out


class AvatarLoraTrainerManager:
    """Singleton manager coordinating one GPU-safe avatar LoRA training job at a time."""

    def __init__(self) -> None:
        self._status = LoraTrainingStatus()
        self._task: asyncio.Task[None] | None = None
        self._cancel_file: Path | None = None
        self._cancel_requested = False

    def get_status(self) -> dict[str, Any]:
        return self._status.model_dump()

    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def request_cancel(self) -> dict[str, Any]:
        if not self.is_running():
            return {"cancelled": False, "status": self.get_status()}
        self._cancel_requested = True
        if self._cancel_file is not None:
            with contextlib.suppress(OSError):
                self._cancel_file.write_text("cancel", encoding="utf-8")
        self._status.message = "Cancelando entrenamiento LoRA..."
        return {"cancelled": True, "status": self.get_status()}

    def start_training(
        self,
        *,
        container: AppContainer,
        avatar_slug: str,
        checkpoint_name: str = "",
        steps: int = 280,
        rank: int = 16,
        resolution: int = 768,
        angle_count: int = 12,
        allow_from_chat: bool = False,
    ) -> dict[str, Any]:
        if self.is_running():
            raise RuntimeError("Ya hay un entrenamiento de LoRA en curso. Espera a que termine o cancélalo.")
        if not allow_from_chat and container.jobs.active_job is not None:
            raise RuntimeError("Hay una generación activa en GPU. Espera a que termine antes de entrenar un LoRA.")

        ent = container.series_bible.get_by_slug(avatar_slug)
        if ent is None or ent.kind != "character":
            raise ValueError(f"Avatar '{avatar_slug}' no encontrado en Biblia → Elenco.")
        ref_path = container.series_bible.resolve_path(ent.reference_image_path)
        if ref_path is None or not ref_path.exists():
            raise ValueError(f"El avatar '{ent.name}' no tiene imagen de referencia en disco.")

        ckpts = container.settings.list_local_sdxl_checkpoints()
        if not ckpts:
            raise ValueError("No hay ningún checkpoint SDXL instalado en `modelos_activos/checkpoints/`.")
        chosen_ckpt = container.settings.select_sdxl_checkpoint(
            prefer_adult=True,
            preferred_checkpoint=checkpoint_name.strip(),
        )

        job_id = f"lora_{uuid.uuid4().hex[:10]}"
        trigger = f"krnav_{ent.slug}"
        lora_filename = f"kronos_avatar_{ent.slug}.safetensors"
        clamped_angles = max(4, min(len(TRAINING_ANGLE_RECIPES), int(angle_count)))
        clamped_steps = max(40, min(800, int(steps)))

        self._cancel_requested = False
        self._cancel_file = container.settings.temp_dir / f"{job_id}.cancel"
        self._cancel_file.unlink(missing_ok=True)
        self._status = LoraTrainingStatus(
            job_id=job_id,
            avatar_slug=ent.slug,
            avatar_name=ent.name,
            state="preparing_dataset",
            phase="preparing_dataset",
            dataset_done=0,
            dataset_total=clamped_angles,
            step=0,
            total_steps=clamped_steps,
            checkpoint_name=chosen_ckpt,
            lora_filename=lora_filename,
            trigger_word=trigger,
            message=f"Iniciando entrenamiento LoRA para {ent.name} ({clamped_angles} ángulos · {clamped_steps} pasos)...",
            started_at=time.time(),
        )
        self._task = asyncio.create_task(
            self._run_job(
                container=container,
                avatar_slug=ent.slug,
                avatar_name=ent.name,
                ref_path=ref_path,
                identity_anchor_en=extract_avatar_identity_anchor_en(ent.visual_prompt_en, ent.gender),
                checkpoint_name=chosen_ckpt,
                trigger_word=trigger,
                lora_filename=lora_filename,
                steps=clamped_steps,
                rank=max(8, min(32, int(rank))),
                resolution=max(512, min(1024, int(resolution))),
                angle_count=clamped_angles,
            )
        )
        return self.get_status()

    async def _run_job(
        self,
        *,
        container: AppContainer,
        avatar_slug: str,
        avatar_name: str,
        ref_path: Path,
        identity_anchor_en: str,
        checkpoint_name: str,
        trigger_word: str,
        lora_filename: str,
        steps: int,
        rank: int,
        resolution: int,
        angle_count: int,
    ) -> None:
        orch = container.orchestrator
        settings = container.settings
        dataset_dir = settings.data_path / "series_bible" / "datasets" / avatar_slug
        dataset_dir.mkdir(parents=True, exist_ok=True)
        bible_dir = settings.data_path / "series_bible"
        neutral_ref = bible_dir / f"{avatar_slug}_neutral.png"
        cutout_ref = bible_dir / f"{avatar_slug}_cutout.png"

        async with orch.vram.gpu_lock:
            try:
                # Step 1: Always feed the pristine un-carved original portrait (`ref_path`) to FLUX.1 Kontext
                # so MobileSAM cutouts can NEVER clip blonde/fine hair strands out of the training dataset!
                effective_ref = ref_path
                if not cutout_ref.exists() or cutout_ref.stat().st_size <= 1024:
                    with contextlib.suppress(Exception):
                        await extract_avatar_cutout(
                            settings=settings,
                            source_image_path=ref_path,
                            out_cutout_rgba=cutout_ref,
                            out_neutral_rgb=neutral_ref,
                        )

                # Step 2: Generate missing multi-angle identity-locked dataset images with FLUX.1 Kontext Dev
                recipes = TRAINING_ANGLE_RECIPES[:angle_count]
                existing_done = sum(1 for tag, _ in recipes if (dataset_dir / f"{tag}.png").exists())
                self._status.dataset_done = existing_done
                if existing_done < len(recipes):
                    flux_ready = (settings.comfyui_models_root / "unet" / settings.flux_kontext_unet).exists()
                    if not flux_ready:
                        raise RuntimeError("FLUX.1 Kontext Dev es necesario para generar los ángulos del dataset.")
                    fast_loras = settings.detect_local_fast_loras()
                    use_turbo = bool(fast_loras.get("flux_turbo_available"))
                    await orch.vram.prepare_for_comfyui(enforce_thresholds=True)
                    await orch.image_engine.ensure_running()
                    try:
                        for idx, (tag, desc_en) in enumerate(recipes, start=1):
                            if self._cancel_requested:
                                self._status.state = "cancelled"
                                self._status.message = "Entrenamiento cancelado durante generación de dataset."
                                return
                            img_dest = dataset_dir / f"{tag}.png"
                            cap_dest = dataset_dir / f"{tag}.txt"
                            if img_dest.exists() and img_dest.stat().st_size > 4096:
                                if not cap_dest.exists():
                                    cap_dest.write_text(f"{trigger_word}, {desc_en}", encoding="utf-8")
                                continue
                            self._status.message = (
                                f"Generando ángulo {idx}/{len(recipes)} del dataset de {avatar_name} (FLUX Kontext)..."
                            )
                            trait_lock = (
                                f" MUST keep exact permanent physical traits: {identity_anchor_en} — "
                                "never alter hair color, eye color, ethnicity, or skin tone."
                                if identity_anchor_en
                                else ""
                            )
                            pos = (
                                "Keep the EXACT same adult fictional person from the reference photo: "
                                "preserve identical facial structure, exact eye color, nose, lips, eyebrows, "
                                f"exact hair color and hairstyle, skin tone, and body proportions.{trait_lock} "
                                f"Completely replace the original background and dress naturally in modest fitted studio attire for: "
                                f"{desc_en}, photorealistic 35mm photography, natural skin texture, crisp focus, no text, no watermark."
                            )
                            plan = PromptPlan(
                                modality="image",
                                mode="edit",
                                profile_id="realism",
                                image_engine="flux_kontext",
                                checkpoint_name=settings.flux_kontext_unet,
                                scene_context=desc_en,
                                positive_prompt=pos,
                                negative_prompt="",
                                edit_instruction=pos,
                                assistant_reply="Ángulo de dataset.",
                                params=GenerationParams(
                                    width=896,
                                    height=1120,
                                    steps=8 if use_turbo else 16,
                                    guidance=2.5,
                                    sampler_name="euler",
                                    scheduler="beta",
                                    denoise=1.0,
                                    seed=secrets.randbelow(2_000_000_000) + 1,
                                    detailer_mode="off",
                                    use_fast_lora=use_turbo,
                                ),
                                brain_provider="ollama",
                                brain_model="dataset_builder",
                            )
                            res = await orch.image_engine.execute(
                                plan=plan,
                                generation_id=f"{self._status.job_id}_{idx:02d}",
                                output_dir=dataset_dir,
                                input_image_path=effective_ref,
                            )
                            if res.output_path != img_dest:
                                res.output_path.replace(img_dest)
                            cap_dest.write_text(f"{trigger_word}, {desc_en}", encoding="utf-8")
                            self._status.dataset_done = idx
                    finally:
                        with contextlib.suppress(Exception):
                            await orch.vram.release_comfyui(free_memory=True)

                if self._cancel_requested:
                    self._status.state = "cancelled"
                    self._status.message = "Entrenamiento LoRA cancelado."
                    return

                # Step 3: Release ALL VRAM (Ollama + LM Studio + ComfyUI) before isolated LoRA training
                self._status.state = "training"
                self._status.phase = "load_checkpoint"
                self._status.message = f"Liberando GPU y preparando entrenamiento SDXL ({checkpoint_name})..."
                await orch.vram.release_all()
                await asyncio.sleep(1.0)

                out_lora = settings.comfyui_models_root / "loras" / lora_filename
                ckpt_path = settings.comfyui_models_root / "checkpoints" / checkpoint_name
                tmp = settings.temp_dir
                tmp.mkdir(parents=True, exist_ok=True)
                job_file = tmp / f"{self._status.job_id}.job.json"
                res_file = tmp / f"{self._status.job_id}.res.json"
                prog_file = tmp / f"{self._status.job_id}.prog.json"

                worker_job = {
                    "checkpoint_path": str(ckpt_path),
                    "dataset_dir": str(dataset_dir),
                    "output_lora_path": str(out_lora),
                    "trigger_word": trigger_word,
                    "steps": steps,
                    "rank": rank,
                    "resolution": resolution,
                    "learning_rate": 1.2e-4,
                    "grad_accum": 2,
                    "progress_file": str(prog_file),
                    "cancel_file": str(self._cancel_file) if self._cancel_file else "",
                }
                job_file.write_text(json.dumps(worker_job, ensure_ascii=False), encoding="utf-8")

                proc = await asyncio.create_subprocess_exec(
                    str(settings.comfyui_python),
                    str(LORA_WORKER_PATH),
                    str(job_file),
                    str(res_file),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )

                # Poll worker progress JSON cleanly until subprocess exits
                while proc.returncode is None:
                    if prog_file.exists():
                        with contextlib.suppress(Exception):
                            p_data = json.loads(prog_file.read_text(encoding="utf-8"))
                            self._status.phase = str(p_data.get("phase") or self._status.phase)
                            self._status.step = int(p_data.get("step") or self._status.step)
                            self._status.loss = float(p_data.get("loss") or self._status.loss)
                            self._status.eta_s = float(p_data.get("eta_s") or self._status.eta_s)
                            self._status.vram_peak_mb = float(p_data.get("vram_peak_mb") or self._status.vram_peak_mb)
                            if p_data.get("message"):
                                self._status.message = str(p_data["message"])
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=1.5)
                    except TimeoutError:
                        continue

                _, stderr_bytes = await proc.communicate()
                report: dict[str, Any] = {}
                if res_file.exists():
                    with contextlib.suppress(Exception):
                        report = json.loads(res_file.read_text(encoding="utf-8"))

                for f_clean in (job_file, res_file, prog_file, self._cancel_file):
                    if f_clean is not None:
                        f_clean.unlink(missing_ok=True)

                if report.get("cancelled") or self._cancel_requested:
                    self._status.state = "cancelled"
                    self._status.message = "Entrenamiento LoRA cancelado y GPU liberada."
                    return

                if proc.returncode != 0 or not report.get("ok") or not out_lora.exists():
                    err_msg = str(
                        report.get("error")
                        or stderr_bytes.decode("utf-8", errors="ignore").strip()[-400:]
                        or "El worker de entrenamiento LoRA falló."
                    )
                    raise RuntimeError(err_msg)

                # Bind trained LoRA onto avatar in SQLite Series Bible!
                container.series_bible.assign_lora_to_entity(
                    avatar_slug,
                    lora_filename=lora_filename,
                    trigger_word=trigger_word,
                    strength=0.90,
                    checkpoint=checkpoint_name,
                )
                self._status.state = "completed"
                self._status.phase = "completed"
                self._status.step = steps
                self._status.loss = float(report.get("final_loss") or self._status.loss)
                self._status.vram_peak_mb = float(report.get("vram_peak_mb") or self._status.vram_peak_mb)
                self._status.message = (
                    f"LoRA '{lora_filename}' entrenado y vinculado a {avatar_name} "
                    f"({report.get('size_mb')} MB · {int(report.get('duration_s') or 0)}s · pico {int(self._status.vram_peak_mb)} MiB VRAM). "
                    "Ya puedes generar en nivel Explícito con identidad fija."
                )
            except Exception as exc:  # noqa: BLE001
                self._status.state = "failed"
                self._status.error = str(exc)
                self._status.message = f"Error entrenando LoRA: {exc}"
            finally:
                if self._cancel_file is not None:
                    self._cancel_file.unlink(missing_ok=True)
