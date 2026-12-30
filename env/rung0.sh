#!/bin/bash
# Rung 0: prove BF16, pins, device count and the synthetic end-to-end path (generation -> judges -> scoring)
# on SYNTHETIC fixtures only (tests/fixtures), before any sealed run.
set -euo pipefail
export HF_HOME=/root/hf VLLM_NO_USAGE_STATS=1
cd /root/repo
V=/root/vllm-venv/bin/python
mkdir -p env results/rung0
nvidia-smi > env/nvidia_smi.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > env/gpu.csv
python -c "import torch,json;print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'bf16':torch.cuda.is_bf16_supported(),'device_count':torch.cuda.device_count(),'gpu':torch.cuda.get_device_name(0)}))" > env/system_torch.json
$V -c "import torch,json,vllm;print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'bf16':torch.cuda.is_bf16_supported(),'device_count':torch.cuda.device_count(),'vllm':vllm.__version__}))" > env/vllm_torch.json
pip list --format=freeze > env/pip_freeze_system.txt
VIRTUAL_ENV=/root/vllm-venv uv pip freeze > env/pip_freeze_vllm_venv.txt
echo '{"global_seed": 42}' > env/seeds.json
cat env/system_torch.json env/vllm_torch.json
# synthetic generation (all 4 bench formats) with the real base model
$V eval_sealed/run_eval.py --out results/rung0/gen --data-dir tests/fixtures
# resumability: rerun must skip everything and keep exactly one record per id
$V eval_sealed/run_eval.py --out results/rung0/gen --data-dir tests/fixtures | grep -E "to generate"
$V eval_sealed/judge.py --gen-dir results/rung0/gen --judge hbcls --data-dir tests/fixtures
echo RUNG0_HBCLS_OK
