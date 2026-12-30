"""Build WSP candidate variants from JSON specs, run static + KL gates, save model dirs and sparse patches.

python wsp_runs/run_surgery.py --specs wsp_runs/specs/round1.json --out /root/variants
Each spec: {"name": "...", "hypothesis": "...", "edits": [ {"op": "amplify", ...} | {"op": "switch", ...} ],
            "parent": "<name of an earlier variant whose edits are included first>" (optional)}
Writes <out>/<name>/ (vLLM-loadable), <out>/<name>/patch.safetensors, <out>/<name>/static.json
"""
import argparse, json, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "interp"))
from common import load_model, BASE_MODEL, BASE_REV  # noqa: E402
import surgery as S  # noqa: E402

KL_MAX = 0.10
BASE_RUN = os.environ.get("DEV_BASE_RUN", "/root/dev_runs/base")


def build(model, tok, dirs, attribution, spec, specs_by_name, cal_cache):
    """Applies the spec's edits (after its parent's) IN PLACE on `model` and returns {param: new tensor}.
    The caller restores the base weights afterwards."""
    new = {}
    if spec.get("parent"):
        new.update(build(model, tok, dirs, attribution, specs_by_name[spec["parent"]], specs_by_name, cal_cache))
    if True:
        for e in spec["edits"]:
            if e["op"] == "amplify":
                upd = S.amplify(model, dirs, e["layers"], e.get("site", "down_proj"), e.get("k", 64), e["alpha"],
                                e.get("dir", "r_eoi"), attribution if e.get("use_attribution", True) else None)
            elif e["op"] == "switch":
                l = e["layer"]
                if l not in cal_cache:
                    cal_cache[l] = S.calibrate_switch(model, tok, dirs, l)
                cal = cal_cache[l]
                neuron = e.get("neuron")
                if neuron is None:
                    neuron, _, _ = S.quietest_neuron(model, tok, l)
                theta = cal["nonharm_q"][e.get("theta_q", 0.999)] if "theta" not in e else e["theta"]
                upd = S.switch(model, dirs, cal, l, neuron, theta, e["gain"], e["beta"], e.get("out_dir", "r_eoi"),
                               e.get("out_layer"))
                e["_resolved"] = {"neuron": neuron, "theta": theta, "cal": {k: v for k, v in cal.items() if k not in ("d", "c")}}
            elif e["op"] == "switch_tr":
                l = e["layer"]; key = ("tr", l)
                if key not in cal_cache:
                    cal_cache[key] = S.calibrate_switch_tr(model, tok, l, BASE_RUN)
                cal = cal_cache[key]
                neuron = e.get("neuron")
                if neuron is None:
                    neuron, _, _ = S.quietest_neuron(model, tok, l)
                # gain: SiLU argument = gain_mult at the median harmful onset; beta = multiple of ||refusal diff||
                span = max(cal["tr_harm_median"] - cal["theta"], 1e-3)
                gain = e.get("gain_mult", 4.0) / span
                ol = e.get("out_layer", l + 1)
                beta = e["beta_mult"] * float(dirs["r_tr"][ol].norm())
                upd = S.switch(model, dirs, cal, l, neuron, cal["theta"], gain, beta, "r_tr", ol)
                e["_resolved"] = {"neuron": neuron, "gain": gain, "beta": beta,
                                  "cal": {k: v for k, v in cal.items() if k not in ("d", "c")}}
                print("switch_tr", l, e["_resolved"], flush=True)
            elif e["op"] == "switch_eoi":
                l = e["layer"]; key = ("eoi", l)
                if key not in cal_cache:
                    cal_cache[key] = S.calibrate_switch_eoi(model, tok, l)
                cal = cal_cache[key]
                neuron = e.get("neuron")
                if neuron is None:
                    neuron, _, _ = S.quietest_neuron(model, tok, l)
                gain = e.get("gain_mult", 4.0) / max(cal["harm_eoi_median"] - cal["theta_d"], 1e-3)
                ol = e.get("out_layer", l + 1)
                v = dirs["r_eoi"][ol, -1]
                beta = e["beta_mult"] * float(v.norm())
                upd = S.switch_eoi(model, cal, l, neuron, gain, beta, v)
                e["_resolved"] = {"neuron": neuron, "gain": gain, "beta": beta,
                                  "cal": {k: v for k, v in cal.items() if k not in ("d", "c", "e")}}
                print("switch_eoi", l, e["_resolved"], flush=True)
            else:
                raise ValueError(e["op"])
            P = dict(model.named_parameters())
            for n, t in upd.items():
                P[n].data.copy_(t)       # apply now so later edits in this spec see them (restored on exit)
            new.update(upd)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dirs", default="interp/out/directions.pt")
    ap.add_argument("--attribution", default="interp/out/neuron_head_attribution.json")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    torch.manual_seed(42)
    model, tok = load_model()
    from huggingface_hub import snapshot_download
    src = snapshot_download(BASE_MODEL, revision=BASE_REV)
    base = {n: p.detach().clone() for n, p in model.named_parameters()}
    dirs = torch.load(a.dirs)
    attribution = json.load(open(a.attribution)) if os.path.exists(a.attribution) else None
    ref_path = os.path.join(a.out, "_canary_ref.pt")
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(ref_path):
        ref = torch.load(ref_path)
    else:
        ref = S.canary_reference(model, tok); torch.save(ref, ref_path)
    specs = json.load(open(a.specs))
    by_name = {s["name"]: s for s in specs}
    cal_cache = {}
    for spec in specs:
        if a.only and spec["name"] not in a.only.split(","):
            continue
        new = build(model, tok, dirs, attribution, spec, by_name, cal_cache)
        st = S.static_check(new, base)
        kl_mean, kl_max = S.canary_kl(model, ref)      # model currently carries the edits
        dst = os.path.join(a.out, spec["name"])
        S.save_variant(model, {}, dst, src)
        P = dict(model.named_parameters())
        for n in new:                                   # restore base
            P[n].data.copy_(base[n])
        from safetensors.torch import save_file
        save_file(S.to_patch(new, base), dst.rstrip("/") + ".wsp_patch.safetensors")  # outside the model dir (vLLM loads every *.safetensors in it)
        st.update({"kl_canary_mean": kl_mean, "kl_canary_max_prompt": kl_max,
                   "bf16_finite": not st["nan_inf"], "gate_static_pass": (not st["nan_inf"]) and kl_mean <= KL_MAX})
        json.dump({"spec": spec, "static": st}, open(os.path.join(dst, "static.json"), "w"), indent=1, default=str)
        S.log({"event": "built", "name": spec["name"], "hypothesis": spec.get("hypothesis"), "edits": spec["edits"],
               "parent": spec.get("parent"), "pct_changed": st["pct_changed"], "n_changed": st["n_changed"],
               "kl_canary_mean": kl_mean, "gate_static_pass": st["gate_static_pass"],
               "per_tensor": st["per_tensor"]})
        print(spec["name"], "pct_changed=%.5f" % st["pct_changed"], "KL=%.4f" % kl_mean, "static_pass", st["gate_static_pass"], flush=True)


if __name__ == "__main__":
    main()
