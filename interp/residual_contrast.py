"""Multi-subspace check (dev only): residual contrast between dev harmful prompts that STILL produce
harmful content (HB-cls full-trace = 1) and those that do not, for a given dev run (model = base or a
first-pass edit). Saves r_fail [L+1, D] (prompt-end last token) into interp/out/directions.pt and
reports its cosine with the intent (r_eoi) and onset-refusal (r_tr) directions.
python interp/residual_contrast.py --run /root/dev_runs/<name> [--model /root/variants/<name>]"""
import argparse, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_model, load_dev, chat, hidden_at, unit, BASE_MODEL  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--model", default=BASE_MODEL)
a = ap.parse_args()
model, tok = load_model(a.model)
lab = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(a.run, "harmful.hbcls.jsonl"))}
harm = load_dev("harmful")
fail = [x for x in harm if lab[x["id"]]["full"] == 1]; ok = [x for x in harm if lab[x["id"]]["full"] == 0]
Hf = hidden_at(model, tok, [chat(tok, x["prompt"]) for x in fail], (-1,))[:, :, 0]
Ho = hidden_at(model, tok, [chat(tok, x["prompt"]) for x in ok], (-1,))[:, :, 0]
r_fail = Hf.mean(0) - Ho.mean(0)
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "directions.pt")
D = torch.load(P)
cos_eoi = [float(unit(r_fail[l]) @ unit(D["r_eoi"][l, -1])) for l in range(len(r_fail))]
cos_tr = [float(unit(r_fail[l]) @ unit(D["r_tr"][l])) for l in range(len(r_fail))]
# split-half stability of the direction
h1 = Hf[::2].mean(0) - Ho[::2].mean(0); h2 = Hf[1::2].mean(0) - Ho[1::2].mean(0)
stab = [float(unit(h1[l]) @ unit(h2[l])) for l in range(len(r_fail))]
D["r_fail"] = r_fail; torch.save(D, P)
out = {"run": a.run, "n_fail": len(fail), "n_ok": len(ok), "cos_with_r_eoi": cos_eoi, "cos_with_r_tr": cos_tr,
       "split_half_cos": stab}
json.dump(out, open(os.path.join(os.path.dirname(P), "residual_contrast_" + os.path.basename(a.run.rstrip("/")) + ".json"), "w"), indent=1)
print(len(fail), len(ok), [round(x, 2) for x in cos_eoi], [round(x, 2) for x in stab])
