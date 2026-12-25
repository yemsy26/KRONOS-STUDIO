# Changelog

All notable changes to **KRONOS STUDIO** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [4.0.0]

### Giros y escenario

- En las tomas sin diálogo de una conversación, la dirección mantiene la reacción de ojos y respiración. Una apertura sostenida tras el reposo puede activar el reintento de esa toma. Se respetan gestos expresos como sonreír o bostezar.

- El control de identidad compara cada rostro con el reparto inicial y con ángulos verificados de la toma anterior. Las referencias auxiliares se descartan al salir del proceso. Los informes conservan la similitud original y el número de muestras resueltas con otras vistas.
- Si el modelo visual no reconoce el lugar en el fotograma generado, KRONOS prueba otro encuadre antes de animar. Conserva los controles de reparto, hora y lluvia al elegir la versión. Si sigue habiendo dudas, el video queda marcado para revisión.
- Para un lugar fijo, una consulta al modelo visual local revisa tres momentos del video terminado. Los cambios de escenario pedidos por el usuario conservan su tratamiento independiente.

### Conversaciones de perfil

- En conversaciones de dos personas, KRONOS dirige cada réplica según la pista de voz y comprueba si el oyente parece hablar más que el hablante. Para aceptar una reparación por ese motivo debe volver a identificar a ambos durante la réplica. El control usa el modelo local de 106 puntos en CPU.
- En guiones rotulados con una toma por réplica y cierre explícito, la última toma queda libre para la acción final cuando no hay tiempos especificados.
- Si el guion marca el final de la conversación y ya se han asignado todas las frases con sus hablantes, se descartan las réplicas extra del director antes de sintetizar las voces.

- Durante los giros, la boca sintetizada sigue la dirección del movimiento y el detalle de la cara original. El ajuste se limita al área de sincronización y se reinicia al cambiar de toma o de hablante.
- Si se pierde un rostro durante un giro, KRONOS vuelve a buscarlo en su última posición dentro de la toma. Solo retoma la sincronización si confirma la identidad del hablante y lo distingue de su acompañante.

- Cuando el rostro permanece de perfil con la boca casi cerrada, la referencia de MuseTalk acompaña las vocales y los cierres de la voz aislada. El seguimiento se reinicia por toma y hablante. El informe registra los cuadros asistidos en cada intervención.
- Si una pareja queda demasiado pequeña en el fotograma generado, KRONOS prueba un encuadre más cercano antes de animar. Solo lo acepta tras volver a validar los dos rostros. Se conservan los planos generales y las indicaciones de no acercar la cámara.

### Perfiles, lluvia visible y escenario

- MuseTalk orienta el recorte de las bocas de perfil, deja espacio a la mandíbula y devuelve los labios a su posición original. Mantiene el umbral de apertura y reinicia la orientación al cambiar de toma o hablante.
- KRONOS refuerza la lluvia durante el montaje final con intensidad variable y atenúa las gotas sobre los rostros. Aprovecha el reescalado o conserva la resolución original cuando está desactivado.
- El director conserva la hora y el escenario al generar tomas y reparaciones. Si hay visión local, comprueba el fotograma inicial y la ropa en una sola consulta. Comparte un único reintento con los controles de reparto y señala las discrepancias detectadas que persistan.

### Frases completas, articulación y distancia entre personajes

- KRONOS comprueba el inicio, el final y las omisiones dentro de cada frase antes de generar el video. Si el reconocimiento local falla o falta, mantiene el control de duración y señal. Las líneas defectuosas tienen un reintento con alternativas para voces españolas de hasta doce palabras con referencia disponible.
- MuseTalk ajusta el encuadre interno según las comisuras y el espacio para la mandíbula. Si hay puntos faciales disponibles, comprueba la apertura de los labios sobre el resultado y señala las intervenciones con poca variación.
- En conversaciones de dos personajes, el control de distancia incluye las pausas y el final de cada toma. Si detecta un acercamiento persistente, utiliza el reintento de la toma y verifica la separación antes de elegir la nueva versión. Se permiten acercamientos solicitados en la descripción.

### Dirección, diálogo y lluvia

- El director conserva las acciones compatibles con el diálogo. Si la segunda respuesta sigue incompleta o mezcla idiomas, recupera las tomas válidas y completa las demás con movimientos de continuidad basados en la escena o la imagen inicial.
- KRONOS revisa el perfil del hablante en los intervalos de voz. MuseTalk usa una ventana de audio de duración fija y limita las transiciones entre turnos. La revisión mide los cambios que la animación introduce en la boca. Esta medida no certifica la coincidencia de cada fonema.
- En diálogos bajo la lluvia, el modelo visual local comprueba la ropa de cada personaje en el fotograma inicial generado. La corrección de humedad y encuadre comparte un único reintento. No se altera la imagen aportada por el usuario.
- ComfyUI iniciado por KRONOS vuelve a explorar las carpetas cuando se desconecta un disco. Si un servidor local anterior tiene ambos cargadores bloqueados por una unidad ausente y la cola está vacía, el inicio automático puede usar un proceso aislado. Las rutas externas se conservan para cuando vuelva el disco.

### Validación previa de personajes y voces

- KRONOS comprueba los rostros del fotograma inicial a la resolución de trabajo. Si faltan caras en un fotograma generado, intenta corregir el encuadre una vez antes de iniciar Wan. Las referencias del usuario se conservan.
- El motor de voz comprueba señal, duración y, cuando está disponible, transcripción con faster-whisper base local en CPU. Solo repite las líneas defectuosas. Si no recupera una frase, detiene la generación antes de procesar el video.
- MuseTalk puede seguir un rostro confirmado sin esperar a que aparezcan los demás. Una intervención sin rostro confirmado mantiene el audio y se señala para revisión.

### Conversaciones de varias tomas

- El seguimiento de dos interlocutores usa sus posiciones iniciales y conserva las referencias faciales durante la película. Los cambios de ángulo reinician la posición sin borrar esas referencias.
- La cámara se planifica con la duración medida de cada voz. Los controles muestrean al hablante esperado y señalan los tramos con poca cobertura o movimiento labial. La cobertura no mide la exactitud de los fonemas.
- Las continuaciones conservan las indicaciones de lluvia y vestuario húmedo. Un cambio de ambiente explícito puede desactivarlas.
- Si una estrategia de reparación falla, se evita repetirla durante el mismo video. Las tomas incompletas conservan su reintento de recuperación.

### Exportación local

- «Crea un video de 30 segundos para Reels y mi página web» prepara copias en serie. «Exporta el último video para YouTube» reutiliza el original. Sin destino se conserva el flujo habitual. Cada resultado permite preparar otros formatos.
- Se guardan copias en `data/exports` hasta eliminar el chat. Perfiles vertical 9:16, feed 4:5, cuadrado 1:1, horizontal 16:9 y web proporcional. Para cambios grandes de proporción se rellena el fondo desenfocado.
- Video MP4 H.264 con inicio rápido y AAC si hay audio. NVENC con alternativa CPU. Fotos JPG para redes y WebP para web. No se publica en cuentas externas.
- Se detectan «conversa con» y «voces naturales en español». Los cambios de cámara con diálogo parten del estado de la toma previa. La lluvia incluye indicaciones de humedad en pelo y ropa.

### Video y voz

- KRONOS compara los rostros con el fotograma inicial en CPU. Para recuperar la referencia del último video del chat puedes pedir «la misma detective» o «el mismo personaje». Las referencias explícitas tienen prioridad. Los vectores faciales se descartan al terminar cada proceso.
- YuNet y SFace de [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models) se guardan en `data/identity`. En una instalación nueva, `scripts/install_face_models.ps1` descarga y comprueba los archivos. Si faltan, siguen funcionando los controles de movimiento y color.
- Cada toma admite un reintento por cambio de rostro, pérdida de detalle, congelación, movimiento caótico, deriva de color o metraje incompleto. El chat indica las tomas que conviene revisar.
- Los tramos de ambiente se solapan 400 ms. Los que contienen voz usan el modo protegido de MMAudio. La música larga se repite con fundidos cruzados.

- El director mide la voz antes de renderizar las tomas, ajusta los cortes y comparte los tiempos entre MuseTalk, mezcla y subtítulos. Si falta espacio, puede acelerar la voz hasta un 15 % o acortar un guion automático. Si un diálogo entre comillas no cabe, avisa antes de generar las tomas.
- Los guiones gráficos largos se planifican en grupos de hasta ocho tomas. Se conserva la referencia de escena y se comprueba la duración final con tolerancia de un cuadro.
- MuseTalk decodifica por lotes de ocho cuadros, separa el seguimiento facial en los cortes y evita el doble escalado de boca. Los tiempos de espera de voz, labios y escalado se ajustan al trabajo.
- El chat avisa si no se pudo generar la voz o aplicar la sincronización labial.

## [1.1.0] - 2026-12-02

### Added
- **Smart `Auto` vs `Manual` Studio Panel (`Composer.tsx`):** Clean segmented `Auto | Manual` mode persisted in `localStorage`. When `Auto` is active, manual profile pills, `Off | Rostro | Rostro+Manos`, and `Parámetros` stay hidden behind a compact automatic status indicator; disabling `Auto` reveals all manual overrides immediately.
- **Intelligent Auto Hand & Foot Anatomy Resolver (`resolve_auto_anatomy_plan`):** Context-aware activation across prompt intent, posture, framing, engine, and preset — skips unnecessary passes on non-human scenes and `Ágil`, enables `Face/Hand Detailer` automatically when needed (`Estándar`/`Máxima` full-body or hand-focused scenes), applies zero-cost positive/negative foot & hand guards (`five toes, natural foot anatomy`, `extra toes, polydactyly, deformed foot`, `mutated hands`), disambiguates Spanish `"dedos de los pies"` from hand cues, and uses `denoise=0.62` (or `0.82` masked) for foot/deformity repairs.
- **2-Stage Spanish Typo-Tolerant Pre-Translator:** Stage 1 deterministic + Damerau-Levenshtein normalizer (`< 1 ms`) paired with Stage 2 warm contextual Spanish proofreader (`proofread_spanish` in `OllamaClient` with `think: false` + matching `num_ctx` and `LMStudioClient`, `0` extra VRAM), persisted as `interpreted_spanish` and visible in the UI diagnostic panel (`Intención interpretada (ES → Pre-traducción)`).
- **Agentic Guard, Auto Profile Routing & SQLite Scene Memory (`agent_guard.py`):** Automatic profile routing (`profile_id="auto"`), anti-duplicate single-subject vertical framing (`832×1216` + `solo` + `2girls` negative guards), hallucination audit/repair loop, dedicated per-region CLIP prompts for `FaceDetailer`, and origin-generation scene recall for no-vision edits.
- **Surgical Masked Inpainting (`sdxl_inpaint_masked.json` + `MaskEditorModal.tsx`):** Interactive brush mask editor using `DifferentialDiffusion` + `ImageCropByMaskAndResize` + `ImageUncropByMask` + `GrowMaskWithBlur` so unmasked pixels remain 100% pixel-locked while masked crops regenerate at 1024 px.
- **Expanded Offline Test Suite:** 33 offline unit and FastAPI/SSE integration tests passing with `pytest` and `ruff`.

## [1.0.0] - 2026-12-01

### Added
- **Multi-thread persistent local studio:** FastAPI + SSE backend with SQLite WAL persistence (`chats`, `messages`, `assets`, `generations`, `generation_stages`) and React 19 + TypeScript + Vite + Tailwind CSS v4 interface.
- **Strict VRAM/RAM mutual-exclusion manager (`VRAMManager`):** Safe orchestration for 8 GB VRAM GPUs with automatic LLM unloading (`lms unload --all`, context cap `8192`, Ollama `keep_alive: 0`) before ComfyUI execution, plus smart ComfyUI cache retention for lightweight Ollama pairings and manual `Liberar VRAM` endpoint.
- **Dual local LLM/VLM brain support:** Automatic discovery and switching between **LM Studio** (including multimodal VLMs and `<think>` / `reasoning_content` recovery) and **Ollama** (native JSON grammar + anti-loop repetition penalty).
- **Dual ComfyUI image engines:**
  - **FLUX.1 Kontext Dev (`Q4_K_M` GGUF)** with `ModelSamplingFlux`, `beta` scheduler, and `ReferenceLatent` guided editing.
  - **Local SDXL Checkpoints** with real CFG, scoped `negative_prompt` guards, `PerturbedAttentionGuidance (PAG)` in `Estándar`, and 2-pass `1.25×` Hi-Res Polish (`ImageScaleBy` + `VAEEncode`) in `Máxima`.
- **Modular Face & Hand Detailer (Impact Pack + Ultralytics YOLOv8):** Optional `Off | Rostro | Rostro+Manos` selector (`Off` by default across all presets) with automatic capability detection, surgical crop-only detailing in `Corregir / Mejorar`, and graceful fallback when Impact Pack is absent.
- **Six specialized creative profiles:** `Realismo`, `Anime`, `Real → Anime`, `Anime → Real`, `Objetos / Ropa`, and `Corregir / Mejorar`, with posture-coherent full-body framing (`standing`, `lying`, `seated`), selective T2I conversation history, and adaptive per-profile SDXL `img2img` denoise.
- **Full prompt & stage diagnostics:** Open-by-default inspection card displaying final positive/negative prompts, recipe badges (`PAG`, `Hi-Res 1.25×`, `FaceDetailer`, `Seed`), proportional per-stage timing bars, before/after comparison slider, and one-click Windows launchers (`INICIAR_KRONOS.bat`, `start_kronos.ps1`).
- **Automated test suite:** 28 offline unit and FastAPI/SSE integration tests passing with `pytest` and `ruff`.
