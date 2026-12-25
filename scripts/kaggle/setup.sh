set -euo pipefail
cd /kaggle/working/kronos
mkdir -p /tmp/kronos
exec 9>/tmp/kronos/setup.lock
flock -n 9 || { echo "Preparación ya iniciada."; exit 0; }
echo running >/tmp/kronos/state
trap 'echo failed >/tmp/kronos/state' ERR TERM HUP INT
export HF_HOME=/tmp/kronos/hf XDG_CACHE_HOME=/tmp/kronos/cache TORCH_HOME=/tmp/kronos/torch
mkdir -p "$HF_HOME" "$TORCH_HOME" "$XDG_CACHE_HOME"
fetch_code() {
    local dest="$1" repo="$2" rev="$3"
    if test -f "$dest/.$rev"; then return; fi
    mkdir -p "$dest"
    curl -fsSL --retry 2 "https://codeload.github.com/$repo/tar.gz/$rev" | tar -xz --strip-components=1 -C "$dest"
    touch "$dest/.$rev"
}
fetch_code ComfyUI Comfy-Org/ComfyUI 77a66bf383752e8de414fded865bbe72d27e7e7f
fetch_code ComfyUI/custom_nodes/ComfyUI-GGUF city96/ComfyUI-GGUF 6ea2651e7df66d7585f6ffee804b20e92fb38b8a
fetch_code ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite Kosinkadink/ComfyUI-VideoHelperSuite 775ae691ecbab6a6d09a2c186f95d130cf8a10d3
fetch_code ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation Fannovel16/ComfyUI-Frame-Interpolation 1dc610da0a3785753c8746eea1ffda77db1b2665
fetch_code ComfyUI/custom_nodes/ComfyUI-MMAudio kijai/ComfyUI-MMAudio 8eaeb72edc3aaf2059b57f2d96a1f6f689f19ae2
export PIP_CACHE_DIR=/tmp/kronos/pip
echo "Preparando dependencias aisladas..."
python -m venv --without-pip --system-site-packages /tmp/kronos/venv
python -m pip --python /tmp/kronos/venv/bin/python install --disable-pip-version-check -q --no-deps \
    comfyui-frontend-package==1.59.15 comfy-aimdo==0.6.0 comfy-kitchen==0.2.42 \
    torchsde==0.2.6 trampoline==0.1.2 gguf==0.17.1 spandrel==0.4.2 av==17.1.0 \
    simpleeval==1.0.8 torchdiffeq==0.2.5 open_clip_torch ftfy
echo "Verificando y descargando modelos..."
flock /tmp/kronos/download.lock python -u models.py base
/tmp/kronos/venv/bin/python -c 'import torch, gguf, spandrel, av, open_clip; assert torch.cuda.device_count() == 2 and all("T4" in torch.cuda.get_device_name(i) for i in (0, 1)), "Faltan las dos T4"'
echo ready >/tmp/kronos/state
