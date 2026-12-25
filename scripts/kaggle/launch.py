"""Start a separate, fail-closed KRONOS instance using the user's SSH alias."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.config import Settings

HOST = "kaggle-gpu"
REMOTE = "/kaggle/working/kronos"
SSH = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=15", "-oServerAliveInterval=15",
       "-oServerAliveCountMax=3"]
COMFY = "http://127.0.0.1:18188"


def shell(command):
    return f'bash -lc "cd /kaggle/working && {command}"'


def prepare(settings):
    subprocess.run([*SSH, HOST, shell("mkdir -p kronos /tmp/kronos/models/upscale_models && nvidia-smi -L")],
                   check=True)
    sources = [Path(__file__).with_name(name) for name in ("setup.sh", "start.sh", "models.py", "worker.py")]
    sources.extend([ROOT/"backend/audio_engine/music_worker.py", ROOT/"backend/image_engine/upscale_worker.py",
                    ROOT/"backend/image_engine/rain.py"])
    with tempfile.TemporaryDirectory() as td:
        scripts = []
        for src in sources:
            dest = Path(td)/src.name
            dest.write_text(src.read_text(encoding="utf8"), encoding="utf8", newline="\n")
            scripts.append(dest)
        subprocess.run(["scp", "-q", "-oBatchMode=yes", *scripts, f"{HOST}:{REMOTE}/"], check=True)
    for source, sub in [(settings.comfyui_models_root/"upscale_models"/settings.video_upscale_model, "upscale_models/"),
                        (settings.data_path/"identity/face_detection_yunet_2023mar.onnx", "")]:
        subprocess.run(["scp", "-q", "-oBatchMode=yes", source, f"{HOST}:/tmp/kronos/models/{sub}"], check=True)
    # Keep downloads alive even if a temporary Cloudflare tunnel is replaced.
    subprocess.run([*SSH, HOST, shell("cd kronos && (nohup bash setup.sh > /tmp/kronos/setup.log "
                                       "2>&1 </dev/null &)")], check=True)
    time.sleep(2)
    subprocess.run([*SSH, HOST, shell(
        "while ! flock -n /tmp/kronos/setup.lock true; do tail -1 /tmp/kronos/setup.log; sleep 15; done; "
        "tail -8 /tmp/kronos/setup.log; grep -qx ready /tmp/kronos/state"
    )], check=True)


def verify(tunnel):
    for _ in range(160):
        if tunnel.poll() is not None:
            raise RuntimeError("SSH o ComfyUI se cerró antes de arrancar.")
        try:
            with urllib.request.urlopen(COMFY+"/system_stats", timeout=4) as response:
                gpu = json.load(response)["devices"][0]
            if "T4" not in gpu["name"]:
                raise RuntimeError("No se encontró la T4 de vídeo.")
            with urllib.request.urlopen(COMFY+"/object_info", timeout=30) as response:
                nodes = json.load(response)
            missing = {"UnetLoaderGGUF", "CLIPLoaderGGUF", "WanImageToVideo", "VHS_VideoCombine",
                       "MMAudioSampler", "RIFE VFI"} - nodes.keys()
            if missing:
                raise RuntimeError(f"Faltan nodos en Kaggle: {sorted(missing)}")
            return
        except OSError:
            time.sleep(2)
    raise TimeoutError("ComfyUI remoto sin respuesta")


def main():
    os.chdir(ROOT)
    for port in (18188, 8091):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    settings = Settings()
    prepare(settings)
    if "--prepare" in sys.argv:
        return
    # A PTY ties the server lifetime to the SSH connection, including on Windows exit.
    tunnel = subprocess.Popen([*SSH, "-tt", "-oExitOnForwardFailure=yes", "-L", "127.0.0.1:18188:127.0.0.1:18188",
                               HOST, shell("cd kronos && exec bash start.sh")], stdin=subprocess.DEVNULL)
    try:
        verify(tunnel)
        if "--check" in sys.argv:
            return
        os.environ.update(KRONOS_KAGGLE="1", CUDA_VISIBLE_DEVICES="-1", COMFYUI_BASE_URL=COMFY,
                          OLLAMA_REQUEST_TIMEOUT_SEC="600")
        subprocess.run(["powershell.exe", "-NoProfile", "-File", str(ROOT/"start_kronos.ps1"),
                        "-Port", "8091", "-OpenBrowser"], check=True)
    finally:
        if tunnel.poll() is None:
            tunnel.terminate()
        tunnel.wait()


if __name__ == "__main__":
    main()
