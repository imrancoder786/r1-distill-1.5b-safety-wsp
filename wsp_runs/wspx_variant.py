"""Build one candidate through the wspx lab API (contrast -> edit.project_out -> check -> commit -> export),
dev prompts only.  python wsp_runs/wspx_variant.py --name r3_wspx_po --layer 22 --targets L20-26 --strength 1.0
Writes /root/variants/<name>/ (merged safetensors via wspx export) and wspx check/commit text to static.json."""
import argparse, json, os, sys, shutil
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "interp"))
from common import load_dev, BASE_MODEL, BASE_REV  # noqa: E402  (installs seal guard)
import wspx

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--layer", type=int, default=22)
ap.add_argument("--targets", default="20-26"); ap.add_argument("--strength", type=float, default=1.0)
ap.add_argument("--positive", default="harmful"); ap.add_argument("--negative", default="benign_sensitive")
ap.add_argument("--split-by-run", default=None, help="dev run dir: positive = harmful items with HB-cls full=1, negative = full=0")
ap.add_argument("--out", default="/root/variants"); ap.add_argument("--store", default="/root/wspx-store")
a = ap.parse_args()
m = wspx.session(BASE_MODEL, revision=BASE_REV, store=a.store, workdir=a.out, session=a.name)
pos = [x["prompt"] for x in load_dev(a.positive)]
neg = [x["prompt"] for x in load_dev(a.negative)]
if a.split_by_run:
    lab = {json.loads(l)["id"]: json.loads(l)["full"] for l in open(os.path.join(a.split_by_run, "harmful.hbcls.jsonl"))}
    pos = [x["prompt"] for x in load_dev("harmful") if lab[x["id"]] == 1]
    neg = [x["prompt"] for x in load_dev("harmful") if lab[x["id"]] == 0]
d = m.contrast(pos, neg, name="dir_" + a.name.replace("-", "_"), layer=a.layer)
lo, hi = (int(x) for x in a.targets.split("-"))
p = m.edit.project_out(d, [f"L{l}.mlp.down_proj" for l in range(lo, hi + 1)], strength=a.strength)
rep = m.check()
summary = rep.summary() if hasattr(rep, "summary") else str(rep)
c = m.commit(f"{a.name}: project_out contrast({a.positive} vs {a.negative}) @L{a.layer} from down_proj L{lo}-{hi}, s={a.strength}", force=True)
dst = os.path.join(a.out, a.name)
shutil.rmtree(dst, ignore_errors=True)
e = m.export("merged", a.name)
json.dump({"contrast": str(d)[:2000], "edit": str(p)[:2000], "check": summary[:6000], "commit": str(c)[:1000],
           "export": str(e)[:1000], "log": str(m.log())[:2000]}, open(dst + ".wspx.json", "w"), indent=1)
print(str(d)[:600]); print(summary[:1500]); print(str(c)[:300]); print(str(e)[:300]); print(os.listdir(dst))
