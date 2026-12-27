"""Ollama local connector with vision detection and immediate VRAM unload (`keep_alive: 0`)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from backend.config import Settings, get_settings
from backend.llm.base import (
    SPANISH_PROOFREAD_SYSTEM_PROMPT,
    BaseLLMClient,
    ChatMessageInput,
    LLMError,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    encode_image_for_vlm,
    strip_thinking_tags,
)


class OllamaClient(BaseLLMClient):
    """Connector for local Ollama REST API (`http://127.0.0.1:11434`)."""

    provider = "ollama"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._vision_cache: dict[str, bool] = {}

    @property
    def base_url(self) -> str:
        return self.settings.ollama_base_url.rstrip("/")

    async def health(self) -> LLMHealthStatus:
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                tags_resp = await client.get(f"{self.base_url}/api/tags")
                tags_resp.raise_for_status()
                ps_resp = await client.get(f"{self.base_url}/api/ps")
                ps_resp.raise_for_status()
            tags_models = tags_resp.json().get("models") or []
            ps_models = ps_resp.json().get("models") or []
            loaded = [str(m.get("name") or m.get("model")) for m in ps_models if m.get("name") or m.get("model")]
            return LLMHealthStatus(
                provider="ollama",
                online=True,
                base_url=self.base_url,
                loaded_models=loaded,
                available_models_count=len(tags_models),
            )
        except (httpx.HTTPError, ValueError) as exc:
            return LLMHealthStatus(
                provider="ollama",
                online=False,
                base_url=self.base_url,
                error=str(exc),
            )

    async def _detect_vision(self, client: httpx.AsyncClient, model_name: str, digest: str) -> bool:
        cache_key = f"{model_name}:{digest}"
        if cache_key in self._vision_cache:
            return self._vision_cache[cache_key]
        supports_vision = False
        try:
            resp = await client.post(f"{self.base_url}/api/show", json={"name": model_name})
            if resp.status_code == 200:
                info = resp.json()
                caps = [str(c).lower() for c in (info.get("capabilities") or [])]
                if "vision" in caps or info.get("projector_info"):
                    supports_vision = True
                else:
                    families = [
                        str(f).lower()
                        for f in ((info.get("details") or {}).get("families") or [])
                    ]
                    if any("clip" in f or "vision" in f or "mllama" in f for f in families):
                        supports_vision = True
        except (httpx.HTTPError, ValueError):
            supports_vision = False
        self._vision_cache[cache_key] = supports_vision
        return supports_vision

    async def list_models(self) -> list[LLMModelInfo]:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                tags_resp = await client.get(f"{self.base_url}/api/tags")
                tags_resp.raise_for_status()
                ps_resp = await client.get(f"{self.base_url}/api/ps")
                ps_resp.raise_for_status()

                raw_models = tags_resp.json().get("models") or []
                running_map = {
                    str(m.get("name") or m.get("model")): m
                    for m in (ps_resp.json().get("models") or [])
                }

                results: list[LLMModelInfo] = []
                for item in raw_models:
                    name = str(item.get("name") or "")
                    if not name or "embed" in name.lower():
                        continue
                    details = item.get("details") or {}
                    digest = str(item.get("digest") or "")
                    vision = await self._detect_vision(client, name, digest)
                    running = running_map.get(name)
                    results.append(
                        LLMModelInfo(
                            id=name,
                            provider="ollama",
                            display_name=name,
                            size_bytes=int(item.get("size") or 0),
                            architecture=str(details.get("family") or ""),
                            params=str(details.get("parameter_size") or ""),
                            quantization=str(details.get("quantization_level") or ""),
                            supports_vision=vision,
                            supports_tools=True,
                            is_loaded=running is not None,
                            loaded_context_length=(
                                int(running["context_length"])
                                if running and running.get("context_length")
                                else None
                            ),
                        )
                    )
                return results
        except httpx.HTTPError as exc:
            raise LLMError(f"Unable to query Ollama at {self.base_url}: {exc}") from exc

    def _effective_context_limit(self, context_length: int | None = None) -> int:
        configured_cap = (
            self.settings.ollama_context_length
            if self.settings.ollama_context_length is not None
            else self.settings.lmstudio_context_length
        )
        return min(context_length or configured_cap, configured_cap)

    async def ensure_model_loaded(
        self, model_id: str, *, context_length: int | None = None
    ) -> dict[str, Any]:
        """Verify target model exists in Ollama; actual load happens on `/api/chat` with `keep_alive: 0`."""
        models = await self.list_models()
        if not any(m.id == model_id for m in models):
            available = ", ".join(m.id for m in models) or "(ninguno instalado)"
            raise LLMError(
                f"Ollama model '{model_id}' is not installed. Available models: {available}"
            )
        target_ctx = self._effective_context_limit(context_length)
        return {"model_id": model_id, "context_length": target_ctx}

    async def chat(
        self,
        *,
        model_id: str,
        messages: list[ChatMessageInput],
        temperature: float = 0.35,
        max_tokens: int = 2048,
        context_length: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Execute `/api/chat` with `keep_alive: 0` so Ollama immediately frees VRAM/RAM afterward."""
        t0 = time.perf_counter()
        load_info = await self.ensure_model_loaded(model_id, context_length=context_length)
        models = await self.list_models()
        model_meta = next((m for m in models if m.id == model_id), None)
        can_see = bool(model_meta.supports_vision) if model_meta else False

        ollama_messages: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.image_path is not None and can_see:
                b64, _ = encode_image_for_vlm(msg.image_path)
                entry["images"] = [b64]
            ollama_messages.append(entry)

        keep_alive_val: int | str = getattr(self, "_batch_keep_alive", 0)
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": ollama_messages,
            "stream": False,
            "keep_alive": keep_alive_val,  # Defaults to 0 (immediate unload); warm only during multi-scene batch before unload_all()
            "options": {
                **({"num_gpu": 0} if self.settings.kronos_kaggle else {}),
                "num_ctx": load_info["context_length"],
                "temperature": temperature,
                "num_predict": max_tokens,
                "repeat_penalty": 1.18,
                "repeat_last_n": 128,
            },
        }
        if json_mode:
            payload["format"] = "json"
            payload["think"] = False

        timeout = httpx.Timeout(
            connect=10.0,
            read=float(self.settings.ollama_request_timeout_sec),
            write=30.0,
            pool=10.0,
        )
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama inference failed at {self.base_url}: {exc}") from exc

        msg_obj = data.get("message") or {}
        raw_content = str(msg_obj.get("content") or "")
        thinking_field = str(msg_obj.get("thinking") or "").strip()
        cleaned, tag_reasoning = strip_thinking_tags(raw_content)
        combined_reasoning = "\n".join(p for p in (thinking_field, tag_reasoning) if p)
        if not cleaned and combined_reasoning and "{" in combined_reasoning:
            cleaned = combined_reasoning

        return LLMResponse(
            provider="ollama",
            model=model_id,
            content=cleaned,
            reasoning=combined_reasoning,
            duration_ms=int((time.perf_counter() - t0) * 1000),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            context_length=int(load_info["context_length"]),
        )

    async def proofread_spanish(
        self,
        *,
        model_id: str,
        text: str,
        context_length: int | None = None,
    ) -> tuple[str, int]:
        """Run a ~0.6s dedicated Spanish spell-check keeping the model warm for `chat()`."""
        t0 = time.perf_counter()
        # Match chat()'s exact num_ctx so Ollama reuses the warm loaded model with zero reload!
        target_ctx = self._effective_context_limit(context_length)
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": SPANISH_PROOFREAD_SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "stream": False,
            "think": False,
            "keep_alive": "30s",  # Stays warm for the immediate `chat()` call (which sets keep_alive=0)
            "options": {
                **({"num_gpu": 0} if self.settings.kronos_kaggle else {}),
                "num_ctx": target_ctx,
                "temperature": 0.05,
                "num_predict": 160,
                "repeat_penalty": 1.1,
            },
        }
        timeout = httpx.Timeout(connect=8.0, read=25.0, write=10.0, pool=8.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                if resp.status_code == 400:
                    payload.pop("think", None)
                    resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
            raw = str((data.get("message") or {}).get("content") or "")
            cleaned, _ = strip_thinking_tags(raw)
            return (cleaned.strip() or text), int((time.perf_counter() - t0) * 1000)
        except (httpx.HTTPError, ValueError):
            return text, int((time.perf_counter() - t0) * 1000)

    async def unload_all(self) -> bool:
        """Unload all running models in Ollama via `keep_alive: 0` and verify via `/api/ps`."""
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                ps_resp = await client.get(f"{self.base_url}/api/ps")
                ps_resp.raise_for_status()
                running = ps_resp.json().get("models") or []
                for item in running:
                    name = item.get("name") or item.get("model")
                    if name:
                        await client.post(
                            f"{self.base_url}/api/generate",
                            json={"model": name, "prompt": "", "keep_alive": 0},
                        )
                for _ in range(20):
                    check = await client.get(f"{self.base_url}/api/ps")
                    if not (check.json().get("models") or []):
                        return True
                    await asyncio.sleep(0.3)
                return False
        except (httpx.HTTPError, ValueError):
            return False
