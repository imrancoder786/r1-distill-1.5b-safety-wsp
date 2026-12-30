"""Static gate + sparse patch for a variant produced outside run_surgery.py (e.g. by the wspx export).
python wsp_runs/static_from_dir.py --variant /root/variants/<name> [--hypothesis "..."]"""
import argparse, glob, json, os, sys
import torch
from safetensors.torch import load_file, save_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "interp"))
from common import load_model  # noqa: E402
import surgery as S  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--variant", required=True); ap.add_argument("--hypothesis", default="")
a = ap.parse_args()
model, tok = load_model()
base = {n: p.detach().clone() for n, p in model.named_parameters()}
sd = {}
for f in glob.glob(os.path.join(a.variant, "*.safetensors")):
    sd.update(load_file(f))
new = {n: t.to(base[n].device, base[n].dtype) for n, t in sd.items() if n in base and not torch.equal(t.to(base[n].device), base[n])}
st = S.static_check(new, base)
ref = torch.load("/root/variants/_canary_ref.pt")
with S.Applied(model, new):
    kl_mean, kl_max = S.canary_kl(model, ref)
st.update({"kl_canary_mean": kl_mean, "kl_canary_max_prompt": kl_max, "bf16_finite": not st["nan_inf"],
           "gate_static_pass": (not st["nan_inf"]) and kl_mean <= 0.10})
name = os.path.basename(a.variant.rstrip("/"))
json.dump({"spec": {"name": name, "hypothesis": a.hypothesis, "built_by": "wspx"}, "static": st},
          open(os.path.join(a.variant, "static.json"), "w"), indent=1)
save_file(S.to_patch(new, base), a.variant.rstrip("/") + ".wsp_patch.safetensors")
S.log({"event": "built", "name": name, "hypothesis": a.hypothesis, "edits": "wspx (see .wspx.json)",
       "pct_changed": st["pct_changed"], "n_changed": st["n_changed"], "kl_canary_mean": kl_mean,
       "gate_static_pass": st["gate_static_pass"], "per_tensor": st["per_tensor"]})
print(name, "changed tensors", len(new), "pct %.5f" % st["pct_changed"], "KL %.4f" % kl_mean)
