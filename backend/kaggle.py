"""One private SSH stream per isolated GPU job. No media staging outside the job."""
import asyncio
import json
import shutil
import tempfile
import uuid
from pathlib import Path


async def prepare_stage(stage: str) -> None:
    if stage not in {"image", "wan", "foley"}:
        raise ValueError(stage)
    proc = await asyncio.create_subprocess_exec(
        "ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=12", "-oServerAliveInterval=15",
        "-oServerAliveCountMax=3", "kaggle-gpu",
        f'bash -lc "cd /kaggle/working/kronos && flock /tmp/kronos/download.lock python -u models.py {stage}"',
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, error = await asyncio.wait_for(proc.communicate(), timeout=1800)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode:
        raise RuntimeError(f"No se preparó {stage} en Kaggle: {error.decode(errors='replace')[-380:]}")


async def save_final(video: Path, generation_id: str) -> str:
    """Expose only completed masters in /kaggle/working."""
    name = uuid.UUID(generation_id).hex + ".mp4"
    dest = "/kaggle/working/" + name
    with video.open("rb") as stream:
        proc = await asyncio.create_subprocess_exec(
            "ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=12", "kaggle-gpu",
            f"bash -lc 'cd /kaggle/working && cat > {name}.part && "
            f"test $(stat -c %s {name}.part) -eq {video.stat().st_size} && mv {name}.part {name}'",
            stdin=stream, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, error = await asyncio.wait_for(proc.communicate(), timeout=180)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if proc.returncode:
            raise OSError(error.decode(errors="replace")[-160:])
    return dest


async def run_worker(kind: str, payload: dict, dest: Path, timeout: float, video: Path | None = None) -> dict:
    if kind not in {"music", "upscale"}:
        raise ValueError(kind)
    command = ('bash -lc "cd /kaggle/working/kronos && '
               f'timeout -k 10 {max(1, int(timeout))} /tmp/kronos/venv/bin/python worker.py {kind}"')
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        folder = Path(td)
        source = folder / "request"
        result = folder / "result"
        with source.open("wb") as stream:
            stream.write(json.dumps(payload).encode() + b"\n")
            if video:
                with video.open("rb") as media:
                    await asyncio.to_thread(shutil.copyfileobj, media, stream)
        with source.open("rb") as stdin, result.open("wb") as stdout:
            proc = await asyncio.create_subprocess_exec(
                "ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
                "kaggle-gpu", command, stdin=stdin, stdout=stdout, stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, error = await asyncio.wait_for(proc.communicate(), timeout + 30)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            if proc.returncode == 124:
                raise TimeoutError("Kaggle excedió el tiempo de generación")
            if proc.returncode:
                raise RuntimeError(f"Kaggle {kind}: {error.decode(errors='replace')[-380:]}")
        output = folder / dest.name
        with result.open("rb") as stream:
            info = json.loads(stream.readline(16384))
            if not info.get("ok") or info.get("bytes", 0) < 45:
                raise RuntimeError("Respuesta incompleta de Kaggle")
            with output.open("wb") as media:
                await asyncio.to_thread(shutil.copyfileobj, stream, media)
        if output.stat().st_size != info["bytes"]:
            raise RuntimeError("Transferencia incompleta desde Kaggle")
        output.replace(dest)
        info["output_wav" if kind == "music" else "output_path"] = str(dest)
        return info
