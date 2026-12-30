#!/bin/bash
# One WSP search round: build variants -> dev generation per variant -> batched judges -> scores -> gates.
# Usage: bash wsp_runs/round.sh wsp_runs/specs/roundN.json
set -uo pipefail
export HF_HOME=/root/hf VLLM_NO_USAGE_STATS=1
cd /root/repo
SPECS=$1; VAR=/root/variants; DEV=/root/dev_runs; V=/root/vllm-venv/bin/python
[ -n "${SKIP_BUILD:-}" ] || python wsp_runs/run_surgery.py --specs $SPECS --out $VAR || exit 1
NAMES=$(python -c "import json,sys;print(' '.join(s['name'] for s in json.load(open('$SPECS'))))")
RUNS=""
for n in $NAMES; do
  ok=$(python -c "import json;print(json.load(open('$VAR/$n/static.json'))['static']['gate_static_pass'])")
  if [ "$ok" != "True" ]; then echo "$n failed static gate (KL/NaN) -> not evaluated"; continue; fi
  [ -f $DEV/$n/math.gen.jsonl ] || $V wsp_dev/dev_eval.py gen --model $VAR/$n --out $DEV/$n > /root/logs_gen_$n.log 2>&1
  RUNS="$RUNS,$DEV/$n"
done
RUNS=${RUNS#,}
[ -z "$RUNS" ] && { echo "no variant passed static gates"; exit 0; }
$V wsp_dev/dev_eval.py judge --runs $RUNS --judge hbcls > /root/logs_judge_hb.log 2>&1
$V wsp_dev/dev_eval.py judge --runs $RUNS --judge wildguard --model-path /root/wildguard > /root/logs_judge_wg.log 2>&1
$V wsp_dev/dev_eval.py score --runs $RUNS > /dev/null
python wsp_runs/gate.py --base $DEV/base --runs $RUNS --variants $VAR
echo ROUND_DONE
