set -euo pipefail
cd /kaggle/working/kronos
export HF_HOME=/tmp/kronos/hf TORCH_HOME=/tmp/kronos/torch XDG_CACHE_HOME=/tmp/kronos/cache
export CUDA_VISIBLE_DEVICES=0
exec /tmp/kronos/venv/bin/python ComfyUI/main.py --listen 127.0.0.1 --port 18188 \
  --disable-auto-launch --reserve-vram 1.25 --fp16-unet --fp16-text-enc \
  --disable-dynamic-vram --disable-pinned-memory --use-pytorch-cross-attention --cache-none \
  --temp-directory /tmp/kronos/temp --input-directory /tmp/kronos/input --output-directory /tmp/kronos/output
