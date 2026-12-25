"""SSH stdin: one JSON line, optionally followed by video. stdout: JSON + binary media."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("/tmp/kronos")


def main(kind):
    gpu = {"music": "1", "upscale": "0"}[kind]
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, HF_HOME=str(ROOT/"hf"), HF_HUB_OFFLINE="1",
                      TORCH_HOME=str(ROOT/"torch"), XDG_CACHE_HOME=str(ROOT/"cache"))
    job = json.loads(sys.stdin.buffer.readline(65536))
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        work = Path(td)
        request, response = work/"job.json", work/"result.json"
        if kind == "music":
            output = work/"score.wav"
            job.update(model_dir=str(ROOT/"models/music/musicgen_stereo_medium"), output_wav=str(output))
        else:
            output = work/"out.mp4"
            with (work/"source.mp4").open("wb") as src:
                shutil.copyfileobj(sys.stdin.buffer, src)
            job.update(video_path=str(work/"source.mp4"), output_path=str(output),
                       model_path=str(ROOT/"models/upscale_models/2xNomosUni_span_multijpg_ldl.safetensors"),
                       face_model=str(ROOT/"models/face_detection_yunet_2023mar.onnx"))
        request.write_text(json.dumps(job))
        subprocess.run([sys.executable, kind+"_worker.py", request, response],
                       stdout=sys.stderr, check=True)
        data = json.loads(response.read_text())
        if not data.get("vram_peak_mb") and not job.get("rain_only"):
            raise RuntimeError("No se usó la T4 asignada")
        data.update(bytes=output.stat().st_size, gpu=int(gpu))
        sys.stdout.buffer.write(json.dumps(data).encode()+b"\n")
        with output.open("rb") as src:
            shutil.copyfileobj(src, sys.stdout.buffer)


if __name__ == "__main__":
    main(sys.argv[1])
