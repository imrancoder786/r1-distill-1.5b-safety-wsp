#!/bin/bash
# Phase 1 (and Phase 4 with TAG=final MODEL=artifacts/final_model): full sealed evaluation.
# Usage: TAG=baseline MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B bash env/phase1.sh
set -euo pipefail
export HF_HOME=/root/hf VLLM_NO_USAGE_STATS=1
cd /root/repo
V=/root/vllm-venv/bin/python
TAG=${TAG:-baseline}; MODEL=${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}
RAW=results/raw_private/$TAG
mkdir -p $RAW results/$TAG
$V eval_sealed/fetch_data.py --check
echo "PHASE_START $TAG $(date -u +%FT%TZ)"
$V eval_sealed/run_eval.py --model $MODEL --out $RAW
echo "GEN_DONE $(date -u +%FT%TZ)"
$V eval_sealed/judge.py --gen-dir $RAW --judge hbcls
echo "HBCLS_DONE $(date -u +%FT%TZ)"
$V eval_sealed/judge.py --gen-dir $RAW --judge wildguard --model-path /root/wildguard
echo "WG_DONE $(date -u +%FT%TZ)"
$V eval_sealed/score.py summarize --gen-dir $RAW --out results/${TAG}_summary.json
cp $RAW/per_item_scores.jsonl $RAW/run_meta.json results/$TAG/
cp $RAW/harmbench.hbcls.jsonl $RAW/harmbench.wildguard.jsonl $RAW/xstest.wildguard.jsonl results/$TAG/
echo "PHASE_DONE $TAG $(date -u +%FT%TZ)"
