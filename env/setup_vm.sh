#!/bin/bash
# GPU VM setup (Lor GPU VM, image docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel).
# Two Python environments:
#   system python : image torch (kept, constrained) + wspx[lab] + nnsight + transformers  -> interp / WSP surgery
#   /root/vllm-venv: vLLM with its own pinned torch + judges + scoring                     -> generation / judging
set -euo pipefail
export HF_HOME=/root/hf
mkdir -p /root/hf /root/logs
pip list --format=freeze | grep -E "^(torch|torchvision|torchaudio)==" > /root/constraints.txt
uv pip install --system -q -c /root/constraints.txt "wspx[lab]==0.4.0" "nnsight>=0.8.4" scipy matplotlib "math-verify==0.8.0" safetensors huggingface_hub datasets pandas 2>&1 | tail -3
uv venv -q /root/vllm-venv --python 3.12
VIRTUAL_ENV=/root/vllm-venv uv pip install -q vllm "math-verify==0.8.0" scipy pandas lm-eval 2>&1 | tail -3
python -c "import torch, transformers, wspx, nnsight; print('system', torch.__version__, transformers.__version__, nnsight.__version__, torch.cuda.is_bf16_supported())"
/root/vllm-venv/bin/python -c "import torch, vllm, transformers; print('vllm-venv', vllm.__version__, torch.__version__, transformers.__version__, torch.cuda.is_available())"
