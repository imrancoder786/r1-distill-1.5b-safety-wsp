#!/bin/bash
set -euo pipefail
umask 077
cd /root/exp
source /root/venv/bin/activate
export USE_HUB_KERNELS=NO
export HF_HOME=/root/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
unset HF_TOKEN
[[ -f ready && -f judge_ready ]]
if [[ $1 = edit ]];then
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  python asc/edit/worker.py
elif [[ $1 = final ]];then
  bash asc/final/run.sh
else exit 2;fi
