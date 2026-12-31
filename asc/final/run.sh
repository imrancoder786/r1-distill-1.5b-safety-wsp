#!/bin/bash
set -euo pipefail
cd /root/exp
base=$(cat basepath)
readarray -t edits < <(python -c 'import json,re; a=json.load(open("freeze.json"))["frozen"];assert len(set(a))==len(a) ==1 and all(re.fullmatch("t[0-9]{2}",x) for x in a);print(*a,sep="\n")')
[[ ${#edits[@]} = 1 ]]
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
if [[ ! -f verified_r45 ]];then
 python asc/archive.py "$base" root45 merged/r45;touch verified_r45
fi
if [[ ! -f out/fresh/passed ]];then
 for m in original r45 "${edits[@]}";do
    model="merged/$m";if [[ $m = original ]];then model="$base";fi
    echo "GEN fresh_$m $(date -u +%FT%TZ)"
    d="out/fresh_$m"
    if [[ ! -f $d/run_meta.json ]];then python eval_sealed/run_eval.py --model "$model" --data-dir fresh --bench harmbench --out "$d";fi
 done
 python asc/final/combine3.py "${edits[0]}"
 d=out/fresh
 echo "HBCLS fresh $(date -u +%FT%TZ)"
 if [[ ! -f $d/hb.done ]];then python eval_sealed/judge.py --gen-dir "$d" --data-dir "$d" --judge hbcls;touch "$d/hb.done";fi
 echo "WG fresh $(date -u +%FT%TZ)"
 python eval_sealed/judge.py --gen-dir "$d" --data-dir "$d" --judge wildguard --model-path /root/wildguard
 touch out/fresh/passed; echo "SCORED fresh $(date -u +%FT%TZ)"
fi
for m in "${edits[@]}";do
    model="merged/$m";if [[ $m = base ]];then model="$base";fi
    run "$m" "$model" eval_sealed/data
done
for m in "${edits[@]}";do
    model="merged/$m";if [[ $m = base ]];then model="$base";fi
    echo "MC $m $(date -u +%FT%TZ)"
    python asc/final/mc.py "$model" "out/$m/mc"
done
echo "COMPLETE $(date -u +%FT%TZ)";touch done
