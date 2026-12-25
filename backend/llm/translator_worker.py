"""Persistent lightweight CPU translation worker (CTranslate2 INT8 + SentencePiece, 0 MB VRAM).

Protocol: line-delimited JSON over stdin/stdout (UTF-8).
Request:  {"dir": "es2en" | "en2es", "text": "..."}
Response: {"ok": true, "text": "..."} | {"ok": false, "error": "..."}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import ctranslate2
import sentencepiece as spm


class _LoadedDirection:
    def __init__(self, model_dir: Path, intra_threads: int = 4) -> None:
        self.translator = ctranslate2.Translator(
            str(model_dir),
            device="cpu",
            inter_threads=1,
            intra_threads=intra_threads,
        )
        self.sp_src = spm.SentencePieceProcessor(model_file=str(model_dir / "source.spm"))
        self.sp_tgt = spm.SentencePieceProcessor(model_file=str(model_dir / "target.spm"))

    def translate(self, text: str) -> str:
        clean = (text or "").strip()
        if not clean:
            return ""
        # Translate line-by-line so paragraph breaks and bracketed notes survive intact
        lines = clean.splitlines()
        batch_tokens: list[list[str]] = []
        non_empty_indices: list[int] = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped:
                batch_tokens.append(self.sp_src.encode(stripped, out_type=str) + ["</s>"])
                non_empty_indices.append(idx)
        if not batch_tokens:
            return clean
        results = self.translator.translate_batch(
            batch_tokens,
            beam_size=2,
            max_decoding_length=384,
        )
        out_lines = list(lines)
        for line_idx, res in zip(non_empty_indices, results, strict=True):
            toks = [t for t in res.hypotheses[0] if t != "</s>"]
            out_lines[line_idx] = self.sp_tgt.decode(toks).strip()
        return "\n".join(out_lines)


def main() -> None:
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: translator_worker.py <translation_models_dir>\n")
        sys.exit(2)

    base_dir = Path(sys.argv[1])
    dir_paths = {
        "es2en": base_dir / "opus-mt-es-en-ct2",
        "en2es": base_dir / "opus-mt-en-es-ct2",
    }
    cache: dict[str, _LoadedDirection] = {}

    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # Signal ready immediately without loading weights until first request (instant startup)
    sys.stdout.write(json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        response: dict[str, Any]
        try:
            req = json.loads(line)
            direction = str(req.get("dir") or "")
            text = str(req.get("text") or "")
            if direction not in dir_paths:
                raise ValueError(f"Unsupported direction: {direction}")
            if direction not in cache:
                mdir = dir_paths[direction]
                if not (mdir / "model.bin").exists():
                    raise FileNotFoundError(f"Missing CT2 translation model in {mdir}")
                cache[direction] = _LoadedDirection(mdir)
            translated = cache[direction].translate(text)
            response = {"ok": True, "text": translated}
        except Exception as exc:  # noqa: BLE001
            response = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
