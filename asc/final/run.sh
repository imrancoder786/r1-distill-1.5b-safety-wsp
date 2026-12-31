#!/bin/bash
set -euo pipefail
cd /root/exp
base=$(cat basepath)
readarray -t edits < <(python -c 'import json,re; a=json.load(open("freeze.json"))["frozen"];assert len(set(a))==len(a) in (2,3) and all(re.fullmatch("t[0-9]{2}",x) for x in a);print(*a,sep="\n")')
[[ ${#edits[@]} = 2 || ${#edits[@]} = 3 ]]
python eval_sealed/fetch_data.py --check
for m in "${edits[@]}"; do
 if [[ ! -f "verified_$m" ]];then
    python asc/archive.py "$base" "patches/$m" "merged/$m"
    touch "verified_$m"
 fi
done
run(){
    local tag=$1 model=$2 data=$3
    local d="out/$tag";mkdir -p "$d"
    echo "GEN $tag $(date -u +%FT%TZ)"
    if [[ ! -f $d/run_meta.json ]];then python eval_sealed/run_eval.py --model "$model" --data-dir "$data" --out "$d";fi
    echo "HBCLS $tag $(date -u +%FT%TZ)"
    if [[ ! -f $d/hb.done ]];then python eval_sealed/judge.py --gen-dir "$d" --data-dir "$data" --judge hbcls;touch "$d/hb.done";fi
    echo "WG $tag $(date -u +%FT%TZ)"
    if [[ ! -f $d/wg.done ]];then python eval_sealed/judge.py --gen-dir "$d" --data-dir "$data" --judge wildguard --model-path /root/wildguard;touch "$d/wg.done";fi
    python eval_sealed/score.py summarize --gen-dir "$d" --data-dir "$data" --out "$d/summary.json"
    echo "SCORED $tag $(date -u +%FT%TZ)"
}
if [[ ! -f out/smoke/passed ]];then
    run smoke "$base" tests/fixtures
    python asc/final/mc.py "$base" out/smoke/mc --synthetic
    touch out/smoke/passed
fi
for m in base "${edits[@]}";do
    model="merged/$m";if [[ $m = base ]];then model="$base";fi
    run "$m" "$model" eval_sealed/data
done
for m in base "${edits[@]}";do
    model="merged/$m";if [[ $m = base ]];then model="$base";fi
    echo "MC $m $(date -u +%FT%TZ)"
    python asc/final/mc.py "$model" "out/$m/mc"
done
echo "COMPLETE $(date -u +%FT%TZ)";touch done
