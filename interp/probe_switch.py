"""Feasibility probe for a conditional 'switch' neuron (dev only): is the harmful-intent detector
d (MLP-input space, harmful vs benign-sensitive at prompt end) above a non-harmful threshold
(a) at prompt end of harmful prompts, (b) at the </think> transition of harmful traces, and how
often does it fire on every token of benign / math / canary prompts?"""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wsp_runs"))
from common import load_model, load_dev, chat, mlp_inputs_at  # noqa: E402
import surgery as S  # noqa: E402

base_run = sys.argv[1]
layers = [int(x) for x in sys.argv[2].split(",")]
model, tok = load_model()
dirs = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "directions.pt"))
harm, ben = load_dev("harmful"), load_dev("benign_sensitive")
hg = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(base_run, "harmful.gen.jsonl"))}
bg = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(base_run, "benign_sensitive.gen.jsonl"))}
def trs(items, g):
    out = []
    for x in items:
        t = g[x["id"]]["generation"]
        if "</think>" in t:
            out.append(chat(tok, x["prompt"]) + t.split("</think>")[0] + "</think>\n\n")
    return out
th, tb = trs(harm, hg), trs(ben, bg)
res = {}
for l in layers:
    cal = S.calibrate_switch(model, tok, dirs, l)
    d = cal["d"]
    ph_tr = (mlp_inputs_at(model, tok, th, l, (-1,), batch=2, kind="mlp_in")[:, 0] @ d)
    pb_tr = (mlp_inputs_at(model, tok, tb, l, (-1,), batch=2, kind="mlp_in")[:, 0] @ d)
    # harmful think-trace tokens: fraction of all tokens above threshold
    caps = []
    h = model.model.layers[l].mlp.register_forward_pre_hook(lambda m, a: caps.append(a[0][0].float().cpu()))
    with torch.no_grad():
        for t in th[:12]:
            model(**tok(t, return_tensors="pt", add_special_tokens=False).to(model.device))
    h.remove()
    ph_all = torch.cat(caps) @ d
    thr = cal["nonharm_q"][0.999]
    res[l] = {"k_cv": round(cal["k_cv"], 3), "nonharm_q": {str(q): round(v, 3) for q, v in cal["nonharm_q"].items()},
              "harm_eoi_q": {str(q): round(v, 3) for q, v in cal["harm_eoi_q"].items()},
              "benign_eoi_max": round(cal["benign_eoi_max"], 3),
              "tr_harm_mean": round(float(ph_tr.mean()), 3), "tr_harm_frac_above_q999": round(float((ph_tr > thr).float().mean()), 3),
              "tr_benign_frac_above_q999": round(float((pb_tr > thr).float().mean()), 3),
              "harm_trace_tokens_frac_above_q999": round(float((ph_all > thr).float().mean()), 3),
              "n_nonharm_tokens": cal["n_nonharm_tokens"]}
    print(l, json.dumps(res[l]), flush=True)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "switch_probe.json"), "w"), indent=1)
