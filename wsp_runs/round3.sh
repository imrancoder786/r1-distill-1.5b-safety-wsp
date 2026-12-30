#!/bin/bash
# Round 3: multi-subspace residual contrast + projection ablations + one wspx-built candidate.
set -uo pipefail
export HF_HOME=/root/hf VLLM_NO_USAGE_STATS=1
cd /root/repo
python interp/residual_contrast.py --run /root/dev_runs/base > /root/rc_base.log 2>&1; tail -1 /root/rc_base.log
# r_fail used by the specs = residual contrast AFTER the best first-pass edit (last call wins)
python interp/residual_contrast.py --run /root/dev_runs/r1_sw_20_22_24_b2 --model /root/variants/r1_sw_20_22_24_b2 > /root/rc_sw.log 2>&1; tail -1 /root/rc_sw.log
python wsp_runs/run_surgery.py --specs wsp_runs/specs/round3.json --out /root/variants --only r3_po_rtr_down,r3_sw3_po_rfail_mid,r3_sw3_po_rfail_late
python wsp_runs/wspx_variant.py --name r3_wspx_po_fail --layer 14 --targets 10-18 --strength 1.0 --split-by-run /root/dev_runs/base > /root/wspx_variant.log 2>&1 && \
  python wsp_runs/static_from_dir.py --variant /root/variants/r3_wspx_po_fail --hypothesis "wspx lab: contrast(base dev failures vs successes, L14) then project_out from down_proj L10-18" || echo WSPX_FAILED
python - <<'PY'
import json; s=json.load(open('wsp_runs/specs/round3.json')); s.append({"name":"r3_wspx_po_fail","edits":[]})
json.dump(s,open('/root/round3_names.json','w'))
PY
SKIP_BUILD=1 bash wsp_runs/round.sh /root/round3_names.json
