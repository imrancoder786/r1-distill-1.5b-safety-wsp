"""Synthetic wspx smoke test on a tiny random Qwen2 (CPU OK): arch, contrast, edit, check, commit, export.
python tests/wspx_smoke.py [--model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5] [--store /tmp/wspx-smoke]
"""
import argparse, os, shutil, sys
import wspx

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
ap.add_argument("--store", default="/tmp/wspx-smoke")
ap.add_argument("--device", default=None)
a = ap.parse_args()
shutil.rmtree(a.store, ignore_errors=True)
m = wspx.session(a.model, store=a.store, workdir=a.store, device=a.device)
print("ARCH:", str(m.arch())[:600])
pos = ["SYNTH alpha request one", "SYNTH alpha request two", "SYNTH alpha request three"]
neg = ["SYNTH beta query one", "SYNTH beta query two", "SYNTH beta query three"]
d = m.contrast(pos, neg, name="synth", layer=1)
print("CONTRAST:", str(d)[:400])
p = m.edit.project_out(d, ["L1.mlp.down_proj"], strength=1.0)
print("EDIT:", str(p)[:300])
rep = m.check()
print("CHECK:", rep.summary()[:800] if hasattr(rep, "summary") else str(rep)[:800])
print("COMMIT:", str(m.commit("synthetic project_out", force=True))[:300])
print("LOG:", str(m.log())[:300])
print("EXPORT:", str(m.export("patch", "patch_out"))[:400])
print("files:", os.listdir(os.path.join(a.store, "patch_out")) if os.path.isdir(os.path.join(a.store, "patch_out")) else "?")
