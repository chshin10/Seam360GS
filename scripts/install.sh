#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
fi
command -v nvcc >/dev/null || { echo "Set CUDA_HOME to a CUDA 12.4 toolkit." >&2; exit 1; }
export MAX_JOBS="${MAX_JOBS:-3}"
python -m pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --extra-index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./submodules/simple-knn ./submodules/fused-ssim ./submodules/seam360-rasterization
python - <<'PY'
import torch
from fused_ssim import fused_ssim
from simple_knn._C import distCUDA2
from seam360_rasterization import RasterSettings, rasterize
if not torch.cuda.is_available():
    raise SystemExit("CUDA device unavailable")
print(torch.__version__, torch.cuda.get_device_name())
PY
