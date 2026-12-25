# KRONOS STUDIO

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi&logoColor=white)](backend/main.py)
[![React](https://img.shields.io/badge/React-19-61DAFB.svg?logo=react&logoColor=black)](frontend/package.json)
[![ComfyUI](https://img.shields.io/badge/Engine-ComfyUI_FLUX.1_Kontext_%7C_SDXL-f59e0b.svg)](docs/MODELS_SETUP.md)

**KRONOS STUDIO** es un estudio local de generación y edición de imágenes impulsado por **LLMs/VLMs locales** (**LM Studio** u **Ollama**) y **ComfyUI** (**FLUX.1 Kontext Dev** + checkpoints **SDXL** locales), diseñado específicamente para funcionar de forma estable en **GPUs de 8 GB VRAM** mediante exclusión mutua estricta de memoria.

> **100% local y privado:** tus chats, imágenes de referencia, prompts y salidas se almacenan únicamente en SQLite local (`data/kronos.db`) y disco local, sin dependencias ni envíos a la nube.

---

## Tabla de contenidos

- [Arquitectura](#arquitectura)
- [Requisitos de hardware y software](#requisitos-de-hardware-y-software)
- [Instalación paso a paso](#instalación-paso-a-paso)
- [Guía de uso diario](#guía-de-uso-diario)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Pruebas y calidad de código](#pruebas-y-calidad-de-código)
- [Documentación técnica](#documentación-técnica)
- [Licencia](#licencia)

---

## Arquitectura

KRONOS STUDIO desacopla la planificación visual (LLM/VLM) de la síntesis de imagen (ComfyUI) mediante un **gestor de memoria VRAM/RAM con barrera de exclusión mutua**:

```mermaid
flowchart LR
    UI["UI Web (React 19 + Vite + Tailwind v4)"] <-->|"REST + SSE en tiempo real"| API["Backend FastAPI (uvicorn)"]
    API --> DB[("SQLite WAL\nchats / messages / assets / stages")]
    API --> ORCH["KronosOrchestrator"]
    ORCH --> VRAM["VRAMManager\n(Exclusión mutua VRAM/RAM)"]
    VRAM -->|"1. Descarga ComfyUI\n2. Carga LLM (ctx <= 8192)"| BRAIN["Cerebro LLM / VLM\n(LM Studio u Ollama)"]
    BRAIN -->|"PromptPlan JSON validado\n(EN + parámetros)"| ORCH
    VRAM -->|"3. Descarga LLM (lms unload / keep_alive=0)\n4. Verifica VRAM/RAM libre"| COMFY["ComfyUI (--lowvram)\nFLUX.1 Kontext Dev / SDXL + FaceDetailer"]
    COMFY -->|"WebSocket pasos + PNG final"| ORCH
    VRAM -->|"5. Libera VRAM GPU"| COMFY
```

### Principios clave
- **Cero colisiones OOM en 8 GB VRAM:** nunca conviven simultáneamente el LLM/VLM y el modelo de difusión en GPU.
- **Doble motor de imagen:** **FLUX.1 Kontext Dev (`Q4_K_M` GGUF)** con `ModelSamplingFlux` + `ReferenceLatent` (edición guiada) y **SDXL local** con CFG real, `negative_prompt` activo, `PerturbedAttentionGuidance (PAG)` y refinado Hi-Res `1.25×`.
- **Refinado opcional de rostro y manos:** integración modular con `ComfyUI-Impact-Pack` + `ComfyUI-Impact-Subpack` (`YOLOv8` BBOX + `FaceDetailer`), con degradación segura si no está instalado.

---

## Requisitos de hardware y software

| Componente | Mínimo funcional | Recomendado |
| :--- | :--- | :--- |
| **GPU** | NVIDIA CUDA con **8 GB VRAM** (ej. RTX 3060 / RTX 4060) | NVIDIA **8–16 GB VRAM** (Ada / Ampere) |
| **RAM** | **16 GB** (con Ollama 7B) | **32 GB** (para VLMs 26B–35B en LM Studio + offload) |
| **Almacenamiento** | **25 GB libres** en SSD NVMe para modelos | **40+ GB libres** en SSD NVMe |
| **SO** | Windows 10/11 o Linux | Windows 11 (con lanzadores `.bat`/`.ps1` incluidos) |
| **Python** | **3.12+** (`uv` recomendado o `pip`) | Python **3.12.x** + `uv` |
| **Node.js** | **20 LTS+** (`npm`) | Node.js **20 / 22 LTS** |
| **Runtimes externos** | **ComfyUI** + (**Ollama** o **LM Studio**) | ComfyUI con `ComfyUI-GGUF` + Impact Pack + Ollama y LM Studio |

---

## Instalación paso a paso

### 1. Clonar el repositorio

```bash
git clone https://github.com/yemsy26/KRONOS-STUDIO.git
cd KRONOS-STUDIO
```

### 2. Instalar dependencias del backend (Python 3.12+)

Con **`uv`** (recomendado):

```bash
uv sync --python 3.12
```

O con **`pip`** estándar:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
```

### 3. Compilar la interfaz web (React + Vite)

```bash
cd frontend
npm install
npm run build
cd ..
```

### 4. Preparar ComfyUI, modelos y cerebros LLM

Los pesos y el runtime de ComfyUI se mantienen **siempre fuera del repositorio**. Consulta la guía detallada en [docs/MODELS_SETUP.md](docs/MODELS_SETUP.md) para enlaces, carpetas exactas y `extra_model_paths.yaml`.

Resumen de activos necesarios:
- **Motor por defecto (`FLUX.1 Kontext Dev`):**
  - `ComfyUI-GGUF` en `ComfyUI/custom_nodes/`
  - `unet/flux1-kontext-dev-Q4_K_M.gguf`
  - `text_encoders/clip_l.safetensors` y `text_encoders/t5-v1_1-xxl-encoder-Q5_K_M.gguf`
  - `vae/ae.safetensors`
- **Motor secundario opcional (`SDXL`):** cualquier checkpoint `.safetensors` en `checkpoints/` (recomendado en SSD NVMe).
- **Refinado opcional de rostro y manos (`FaceDetailer`):**
  - `ComfyUI-Impact-Pack` + `ComfyUI-Impact-Subpack`
  - `ultralytics/bbox/face_yolov8m.pt` y `ultralytics/bbox/hand_yolov8s.pt`
- **Cerebro local (al menos uno):**
  - **Ollama:** ej. `ollama pull dolphin-mistral:7b` o un VLM como `qwen2.5vl:7b`.
  - **LM Studio:** servidor local activo (`lms server start`) con un modelo multimodal (VLM) o de texto.

### 5. Configurar `.env`

Copia la plantilla de ejemplo y ajusta las rutas a tu instalación local de ComfyUI:

```bash
# Windows PowerShell:
Copy-Item .env.example .env
# Linux / macOS:
# cp .env.example .env
```

Edita `.env` con tus rutas reales (nunca subas `.env` al repositorio):

```env
COMFYUI_ROOT=C:\ruta\a\ComfyUI
COMFYUI_PYTHON=C:\ruta\a\ComfyUI\venv\Scripts\python.exe
COMFYUI_MODELS_ROOT=C:\ruta\a\ComfyUI\models
SDXL_DEFAULT_CHECKPOINT=tu_checkpoint_sdxl.safetensors
```

---

## Guía de uso diario

### Inicio rápido

- **Windows (doble clic):** ejecuta `INICIAR_KRONOS.bat` (compila la UI si falta, inicia Uvicorn en `http://127.0.0.1:8090` y abre el navegador automáticamente).
- **PowerShell:**
  ```powershell
  .\start_kronos.ps1 -OpenBrowser
  # Recompilar frontend antes de arrancar:
  .\start_kronos.ps1 -RebuildUI -OpenBrowser
  # Modo desarrollo (FastAPI --reload + Vite HMR en :5173):
  .\start_kronos.ps1 -Dev
  ```
- **Multiplataforma (manual):**
  ```bash
  uvicorn backend.main:app --host 127.0.0.1 --port 8090
  ```

### Cerebros LLM vs VLM
- **LLM solo texto (ej. `dolphin-mistral:7b` en Ollama):** ideal para generación **Text-to-Image (T2I)** rápida (~7–12 s de planificación). Si adjuntas una imagen en modo edición con un modelo sin visión, la UI muestra un aviso y activa el modo conservador `NO-VISION EDIT MODE` para evitar alucinaciones.
- **VLM con visión (insignia `VLM`, ej. modelos multimodales en LM Studio u Ollama):** inspecciona visualmente la imagen adjunta antes de redactar la instrucción de edición, ideal para `Real → Anime`, `Anime → Real`, `Objetos / Ropa` y `Corregir / Mejorar`.

### Perfiles especializados (`Auto` por defecto)
| Perfil | Uso principal |
| :--- | :--- |
| **Auto** (`auto`, por defecto) | Enrutador inteligente: elige el perfil correcto según tu mandato (evita conflictos T2I vs edición), normaliza typos y activa memoria de escena + anti-duplicado (`solo`). |
| **Realismo** (`realism`) | Fotografía real DSLR, óptica natural, encuadre vertical automático en sujetos individuales de pie y coherencia de postura. |
| **Anime** (`anime`) | Ilustración estilo anime japonés con lineart limpio y cel shading refinado. |
| **Real → Anime** (`real_to_anime`) | Conversión de foto real a anime preservando identidad, pose, ropa y composición. |
| **Anime → Real** (`anime_to_real`) | Traducción de ilustración anime a fotografía real con texturas humanas reales. |
| **Objetos / Ropa** (`objects_apparel`) | Productos, prendas, materiales táctiles y sustitución precisa respetando el entorno pedido. |
| **Corregir / Mejorar** (`enhance_fix`) | Restauración conservadora; con SDXL + `FaceDetailer` ejecuta edición quirúrgica solo sobre rostro/manos sin alterar el fondo. |

### Motores, presets y Face/Hand Detailer
- **Motores:**
  - **`FLUX.1 Kontext` (por defecto):** máxima adherencia a instrucciones y edición guiada con `ReferenceLatent` + `ModelSamplingFlux` + scheduler `beta`.
  - **`SDXL`:** CFG real + `negative_prompt` efectivo, muestreo más rápido en 8 GB VRAM (~22 s en `Ágil` desde NVMe).
- **Presets de calidad:**
  - **`Ágil` (`fast`):** FLUX `14p` (`euler/beta`) · SDXL `20p` 1 MP (`dpmpp_2m/karras`, sin sobrecoste PAG).
  - **`Estándar` (`balanced`):** FLUX `20p` (`euler/beta`) · SDXL `26p` (`dpmpp_2m_sde_gpu/karras` + `PAG 2.0`).
  - **`Máxima` (`quality`):** FLUX `26p` (`euler/beta`) · SDXL `30p` + `PAG 2.5` + **Hi-Res Polish `1.25×`** (`10p` extra `denoise=0.35`).
- **Edición quirúrgica con máscara (`Pintar máscara`):** al adjuntar una imagen puedes pintar con pincel únicamente la zona a cambiar (pies, manos, ropa u objeto). KRONOS usa `DifferentialDiffusion` + `ImageCropByMaskAndResize` + `ImageUncropByMask` para regenerar solo esa zona a 1024 px manteniendo rostro, cuerpo y fondo **100% intactos píxel a píxel**.
- **Pre-traductor tolerante a errores en español (2 etapas):** limpia errores de escritura rápida en español (normalizador determinista + corrector contextual en caliente sin VRAM extra) antes de enrutar perfil/postura y traducir al inglés, mostrando la **`Intención interpretada (ES)`** en el diagnóstico.
- **Modo `Auto` vs `Manual` (refinado de rostro, manos y pies):** el conmutador **`Auto | Manual`** (persistido en `localStorage`) mantiene el panel limpio ocultando ajustes manuales mientras **`Auto`** decide automáticamente perfil, encuadre, `Face/Hand Detailer` (cuando corresponde, omitiendo pasos extra en escenas sin personas o en `Ágil`) y guardas anatómicas + `denoise` para pies/manos; al cambiar a **`Manual`** despliega todos los perfiles, `Off | Rostro | Rostro+Manos` y `Parámetros`.
- **Panel de diagnóstico y control de memoria:** cada respuesta muestra la intención interpretada en español, prompt positivo/negativo exacto enviado a ComfyUI, insignias de receta (`PAG`, `Hi-Res 1.25×`, `Refinado Auto`, `Guardas Pies/Dedos`, `Seed` reutilizable), barras de tiempo por etapa y el botón superior **`Liberar VRAM`** para descargar todos los modelos en reposo.

---

## Estructura del proyecto

```text
KRONOS STUDIO/
├── backend/
│   ├── api/                 # Endpoints REST, SSE, uploads y telemetría
│   ├── core/                # Orchestrator, perfiles, presets y VRAMManager
│   ├── db/                  # SQLite WAL, schema.sql y repositorio
│   ├── image_engine/        # Cliente ComfyUI HTTP/WS y WorkflowBuilder
│   ├── llm/                 # Clientes LM Studio / Ollama y PromptTranslator
│   ├── config.py            # Configuración tipada con pydantic-settings
│   └── main.py              # Entrada FastAPI + servicio de frontend/dist
├── frontend/
│   └── src/                 # UI React 19 + TypeScript + Tailwind CSS v4
├── workflows/
│   └── image/               # Plantillas JSON deterministas (FLUX y SDXL)
├── tests/                   # Suite pytest (33 tests offline + 3 live)
├── docs/
│   ├── ARCHITECTURE.md      # Detalle interno de pipeline, DB y VRAM
│   └── MODELS_SETUP.md      # Guía exacta de modelos, nodos y rutas
├── INICIAR_KRONOS.bat       # Lanzador rápido Windows
├── start_kronos.ps1         # Lanzador PowerShell (-OpenBrowser, -RebuildUI, -Dev)
├── .env.example             # Plantilla neutra de configuración
├── LICENSE                  # Apache License 2.0
├── CONTRIBUTING.md
├── SECURITY.md
└── CHANGELOG.md
```

---

## Verificador de primer arranque y respaldo portable (Comunidad)

Antes de generar por primera vez en una PC nueva, ejecuta el verificador local:

```bash
python scripts/verificar_entorno.py
```

Comprueba automáticamente **Python 3.12+**, **FFmpeg**, **GPU NVIDIA / VRAM**, **RAM**, **Ollama / LM Studio**, **ComfyUI**, modelos de imagen/video, **F5-TTS / Qwen3-TTS**, **Ditto 3D** y la compilación web (`GET /api/system/doctor` expone el mismo diagnóstico por API).

- **Identidad original por instalación:** cada instalación genera y guarda su propia **Biblia de Serie** local (`Personajes`, `Voces` grabadas o clonadas, y `Temporadas`).
- **Respaldo portable (`.zip`):** desde el panel **Biblia de Serie** puedes exportar (`GET /api/series/bible/export`) o importar (`POST /api/series/bible/import`) tu elenco completo, avatares, voces e historial de episodios en un solo archivo `.zip`.

---

## Pruebas y calidad de código

```bash
# Linter Python (ruff)
ruff check backend tests

# Suite completa offline (no requiere GPU ni modelos en disco)
pytest -v -m "not live"

# Compilación estricta TypeScript + Vite
cd frontend && npm run build
```

Para ejecutar las pruebas de integración en vivo contra tu GPU/ComfyUI/LLM locales:

```bash
pytest -v -m live
```

---

## Documentación técnica

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Esquema SQLite WAL, barrera de exclusión mutua VRAM/RAM, streaming SSE/WebSocket y arquitectura preparada para vídeo (V2).
- [docs/MODELS_SETUP.md](docs/MODELS_SETUP.md) — Descarga, estructura de directorios, `extra_model_paths.yaml` y verificación de nodos ComfyUI (`ComfyUI-GGUF`, `Impact-Pack`, `Impact-Subpack`).
- [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md)

---

## Licencia

Distribuido bajo la licencia **Apache License 2.0**. Consulta el archivo [LICENSE](LICENSE) para el texto completo.

Copyright 2026 Ramón Antonio Burgos Jerez (`yemsy26`).
