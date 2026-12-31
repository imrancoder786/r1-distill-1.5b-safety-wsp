#!/bin/bash
set -euo pipefail
umask 077
cd /root/exp
export HF_HOME=/root/hf VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1
unset HF_TOKEN
mkdir -p logs out requests
nvidia-smi >logs/nvidia.txt
pip list --format=freeze | grep -E '^(torch|torchvision|torchaudio)==' >logs/constraints.txt
python -c 'import torch; print(torch.__version__,torch.cuda.get_device_name(0));assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()'
uv pip install --system -q -c logs/constraints.txt "wspx[lab]==0.4.0" "nnsight==0.8.4" "transformers==5.27.1"
pip freeze >logs/system_freeze.txt
uv venv -q /root/venv --python 3.12
source /root/venv/bin/activate
# Keep the image PyTorch intact. vLLM uses its own ABI-pinned torch in this venv as in v1.
uv pip install -q 'huggingface-hub==2.9.0'
python asc/stage.py >logs/stage.log 2>&1 & pid=$!
uv pip install -q -c env/pip_freeze_vllm_venv.txt 'vllm==0.36.0' 'lm-eval==0.4.13' 'math-verify==0.8.0' 'accelerate==1.16.0' 'wspx==0.4.0' scipy pandas matplotlib sentencepiece
uv pip freeze >logs/freeze.txt
python -c 'import vllm,torch,wspx,lm_eval,transformers,accelerate;print(torch.__version__,vllm.__version__,transformers.__version__,torch.cuda.mem_get_info());assert torch.cuda.is_bf16_supported()'
wait $pid
sha256sum -c CODE.sha256 >/dev/null
date -u;touch ready
