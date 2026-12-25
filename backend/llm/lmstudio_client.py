"""LM Studio local connector with dynamic port discovery, 8192 context enforcement, and VLM support."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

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

LMS_PORT_RE = re.compile(r"Server:\s*ON\s*\(port:\s*(\d+)\)", flags=re.IGNORECASE)
UNSUPPORTED_ARCHS = {"dflash", "nomic-bert"}


class LMStudioClient(BaseLLMClient):
    """Connector for LM Studio OpenAI-compatible API + `lms` CLI memory/context control."""

    provider = "lmstudio"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._resolved_base_url: str | None = None

    async def _run_lms(self, *args: str, timeout: float = 30.0) -> tuple[int, str, str]:
        lms_bin = shutil.which("lms")
        if not lms_bin:
            return 127, "", "lms CLI not found in PATH"
        proc = await asyncio.create_subprocess_exec(
            lms_bin,
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return (
            proc.returncode or 0,
            stdout.decode("utf-8", errors="replace").strip(),
            stderr.decode("utf-8", errors="replace").strip(),
        )

    async def resolve_base_url(self, *, force_refresh: bool = False) -> str:
        """Detect live LM Studio server port via `lms status`, falling back to configured ports."""
        if self._resolved_base_url and not force_refresh:
            return self._resolved_base_url

        candidates: list[str] = []
        rc, out, _ = await self._run_lms("status", timeout=8.0)
        if rc == 0 and out:
            match = LMS_PORT_RE.search(out)
            if match:
                candidates.append(f"http://127.0.0.1:{match.group(1)}")

        configured = self.settings.lmstudio_base_url.rstrip("/")
        for url in (configured, "http://127.0.0.1:1235", "http://127.0.0.1:1234"):
            if url not in candidates:
                candidates.append(url)

        async with httpx.AsyncClient(timeout=3.0) as client:
            for url in candidates:
                try:
                    resp = await client.get(f"{url}/v1/models")
                    if resp.status_code == 200:
                        self._resolved_base_url = url
                        return url
                except httpx.HTTPError as exc:
                    logger.debug("LM Studio probe failed for %s: %s", url, exc)
                    continue

        self._resolved_base_url = configured
        return configured

    async def _get_loaded_ps(self) -> list[dict[str, Any]]:
        rc, out, _ = await self._run_lms("ps", "--json", timeout=15.0)
        if rc != 0 or not out:
            return []
        try:
            data = json.loads(out)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    async def _get_installed_ls(self) -> list[dict[str, Any]]:
        rc, out, _ = await self._run_lms("ls", "--json", timeout=15.0)
        if rc != 0 or not out:
            return []
        try:
            data = json.loads(out)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    async def health(self) -> LLMHealthStatus:
        base_url = await self.resolve_base_url(force_refresh=True)
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(f"{base_url}/v1/models")
                resp.raise_for_status()
            models = await self.list_models()
            loaded = [m.id for m in models if m.is_loaded]
            return LLMHealthStatus(
                provider="lmstudio",
                online=True,
                base_url=base_url,
                loaded_models=loaded,
                available_models_count=len(models),
            )
        except (httpx.HTTPError, LLMError, OSError, TimeoutError, ValueError) as exc:
            return LLMHealthStatus(
                provider="lmstudio",
                online=False,
                base_url=base_url,
                error=str(exc),
            )

    async def _assert_server_online(self) -> str:
        """Verify LM Studio HTTP server is actively listening so Auto mode never picks an offline server."""
        base_url = await self.resolve_base_url(force_refresh=True)
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                resp = await client.get(f"{base_url}/v1/models")
                resp.raise_for_status()
            return base_url
        except (httpx.HTTPError, OSError, TimeoutError) as exc:
            raise LLMError(f"LM Studio server is offline at {base_url}: {exc}") from exc

    async def list_models(self) -> list[LLMModelInfo]:
        """List usable local LLM/VLM models from a live LM Studio server, excluding embeddings and drafts."""
        base_url = await self._assert_server_online()
        installed = await self._get_installed_ls()
        loaded_list = await self._get_loaded_ps()
        loaded_by_key = {
            (m.get("modelKey") or m.get("identifier") or ""): m for m in loaded_list
        }

        models: list[LLMModelInfo] = []
        if installed:
            for item in installed:
                if item.get("type") != "llm":
                    continue
                arch = str(item.get("architecture") or "").lower()
                key = str(item.get("modelKey") or "")
                if not key or arch in UNSUPPORTED_ARCHS or "1t-" in key.lower():
                    continue
                loaded_entry = loaded_by_key.get(key)
                quant_obj = item.get("quantization")
                quant = (
                    str(quant_obj.get("name") or "")
                    if isinstance(quant_obj, dict)
                    else str(quant_obj or "")
                )
                models.append(
                    LLMModelInfo(
                        id=key,
                        provider="lmstudio",
                        display_name=str(item.get("displayName") or key),
                        size_bytes=int(item.get("sizeBytes") or 0),
                        architecture=arch,
                        params=str(item.get("paramsString") or ""),
                        quantization=quant,
                        supports_vision=bool(item.get("vision", False)),
                        supports_tools=bool(item.get("trainedForToolUse", False)),
                        is_loaded=loaded_entry is not None,
                        loaded_context_length=(
                            int(loaded_entry["contextLength"])
                            if loaded_entry and loaded_entry.get("contextLength")
                            else None
                        ),
                        max_context_length=(
                            int(item["maxContextLength"]) if item.get("maxContextLength") else None
                        ),
                    )
                )
            return models

        # Fallback to REST /api/v0/models when `lms` CLI is unavailable
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(f"{base_url}/api/v0/models")
                resp.raise_for_status()
                payload = resp.json()
            for item in payload.get("data", []):
                mtype = str(item.get("type") or "").lower()
                arch = str(item.get("arch") or "").lower()
                mid = str(item.get("id") or "")
                if mtype not in ("llm", "vlm") or arch in UNSUPPORTED_ARCHS or "1t-" in mid.lower():
                    continue
                models.append(
                    LLMModelInfo(
                        id=mid,
                        provider="lmstudio",
                        display_name=mid,
                        architecture=arch,
                        quantization=str(item.get("quantization") or ""),
                        supports_vision=(mtype == "vlm"),
                        supports_tools="tool_use" in (item.get("capabilities") or []),
                        is_loaded=(item.get("state") == "loaded"),
                        loaded_context_length=item.get("loaded_context_length"),
                        max_context_length=item.get("max_context_length"),
                    )
                )
        except Exception as exc:
            raise LLMError(f"Unable to query LM Studio models at {base_url}: {exc}") from exc
        return models

    async def ensure_model_loaded(
        self, model_id: str, *, context_length: int | None = None
    ) -> dict[str, Any]:
        """Load target LM Studio model forcing context <= `settings.lmstudio_context_length` (8192)."""
        if self.settings.kronos_kaggle:
            raise LLMError("LM Studio local está desactivado en modo T4.")
        max_ctx = self.settings.lmstudio_context_length
        target_ctx = min(context_length or max_ctx, max_ctx)

        loaded = await self._get_loaded_ps()
        if len(loaded) == 1:
            current = loaded[0]
            current_key = current.get("modelKey") or current.get("identifier")
            current_ctx = int(current.get("contextLength") or 0)
            if current_key == model_id and 0 < current_ctx <= target_ctx:
                return {
                    "model_id": model_id,
                    "reloaded": False,
                    "context_length": current_ctx,
                    "identifier": current.get("identifier") or model_id,
                }

        # Unload any existing model (including same model if context exceeded 8192)
        if loaded:
            rc_u, out_u, err_u = await self._run_lms("unload", "--all", timeout=45.0)
            if rc_u != 0:
                raise LLMError(f"LM Studio failed to unload previous model(s): {err_u or out_u}")
            # Wait briefly for VRAM/RAM release before loading at 8192 context
            for _ in range(25):
                if not await self._get_loaded_ps():
                    await asyncio.sleep(0.5)
                    break
                await asyncio.sleep(0.3)

        rc_l, out_l, err_l = await self._run_lms(
            "load",
            model_id,
            "-c",
            str(target_ctx),
            "--identifier",
            model_id,
            "-y",
            timeout=180.0,
        )
        if rc_l != 0:
            raise LLMError(
                f"Failed to load LM Studio model '{model_id}' with context {target_ctx}: "
                f"{err_l or out_l}"
            )

        # Verify actual loaded context length
        loaded_after = await self._get_loaded_ps()
        matched = next(
            (
                m
                for m in loaded_after
                if m.get("modelKey") == model_id or m.get("identifier") == model_id
            ),
            None,
        )
        if not matched:
            raise LLMError(f"Model '{model_id}' did not appear in `lms ps --json` after load.")
        actual_ctx = int(matched.get("contextLength") or target_ctx)
        if actual_ctx > max_ctx:
            raise LLMError(
                f"LM Studio loaded '{model_id}' with context {actual_ctx} exceeding limit {max_ctx}."
            )

        return {
            "model_id": model_id,
            "reloaded": True,
            "context_length": actual_ctx,
            "identifier": matched.get("identifier") or model_id,
        }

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
        """Send chat/vision completion to LM Studio after enforcing controlled context."""
        t0 = time.perf_counter()
        base_url = await self.resolve_base_url()
        load_info = await self.ensure_model_loaded(model_id, context_length=context_length)

        models = await self.list_models()
        model_meta = next((m for m in models if m.id == model_id), None)
        can_see = bool(model_meta.supports_vision) if model_meta else False

        openai_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.image_path is not None and can_see:
                b64, mime = encode_image_for_vlm(msg.image_path)
                openai_messages.append(
                    {
                        "role": msg.role,
                        "content": [
                            {"type": "text", "text": msg.content},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{b64}"},
                            },
                        ],
                    }
                )
            else:
                openai_messages.append({"role": msg.role, "content": msg.content})

        payload: dict[str, Any] = {
            "model": load_info["identifier"],
            "messages": openai_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        timeout = httpx.Timeout(
            connect=10.0,
            read=float(self.settings.lmstudio_request_timeout_sec),
            write=30.0,
            pool=10.0,
        )
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{base_url}/v1/chat/completions", json=payload)
                if resp.status_code == 400 and json_mode:
                    # Some GGUF backends reject response_format=json_object; retry cleanly without it
                    payload.pop("response_format", None)
                    resp = await client.post(f"{base_url}/v1/chat/completions", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise LLMError(f"LM Studio inference failed at {base_url}: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"LM Studio returned no choices: {data}")
        message_obj = choices[0].get("message") or {}
        raw_content = str(message_obj.get("content") or "")
        reasoning_field = str(message_obj.get("reasoning_content") or "").strip()

        cleaned_content, tag_reasoning = strip_thinking_tags(raw_content)
        combined_reasoning = "\n".join(p for p in (reasoning_field, tag_reasoning) if p)

        # Fallback: if a thinking model placed JSON inside reasoning_content or after unclosed <think>
        if not cleaned_content and combined_reasoning and "{" in combined_reasoning:
            cleaned_content = combined_reasoning

        usage = data.get("usage") or {}

        return LLMResponse(
            provider="lmstudio",
            model=model_id,
            content=cleaned_content,
            reasoning=combined_reasoning,
            duration_ms=int((time.perf_counter() - t0) * 1000),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            context_length=int(load_info["context_length"]),
        )

    async def proofread_spanish(
        self,
        *,
        model_id: str,
        text: str,
        context_length: int | None = None,
    ) -> tuple[str, int]:
        """Run a lightweight dedicated Spanish typo-check before English prompt translation."""
        t0 = time.perf_counter()
        try:
            base_url = await self.resolve_base_url()
            load_info = await self.ensure_model_loaded(model_id, context_length=context_length)
            payload: dict[str, Any] = {
                "model": load_info["identifier"],
                "messages": [
                    {"role": "system", "content": SPANISH_PROOFREAD_SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                "temperature": 0.05,
                "max_tokens": 200,
                "stream": False,
            }
            timeout = httpx.Timeout(connect=8.0, read=30.0, write=10.0, pool=8.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{base_url}/v1/chat/completions", json=payload)
                resp.raise_for_status()
                data = resp.json()
            choices = data.get("choices") or []
            raw = str((choices[0].get("message") or {}).get("content") or "") if choices else ""
            cleaned, _ = strip_thinking_tags(raw)
            return (cleaned.strip() or text), int((time.perf_counter() - t0) * 1000)
        except (httpx.HTTPError, LLMError, ValueError, OSError):
            return text, int((time.perf_counter() - t0) * 1000)

    async def unload_all(self) -> bool:
        rc, _, _ = await self._run_lms("unload", "--all", timeout=45.0)
        return rc == 0 and len(await self._get_loaded_ps()) == 0
