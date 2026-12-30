"""Deterministically recreate the edited model from the original HF base model + the sparse WSP patch.

python reproduce_patch.py --patch artifacts/safety_wsp_patch.safetensors --out /tmp/replayed \
       [--verify artifacts/final_model]

The patch stores, for every edited tensor `name`, `name::idx` (int64 flat indices) and `name::val`
(bf16 values).  Replay = base[name].flatten()[idx] = val; no arithmetic, hence zero bit drift.
With --verify, every tensor of the replayed model is compared with torch.equal against the reference.
"""
import argparse, json, os, shutil, sys
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

BASE_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
BASE_REV = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", default=None)
    a = ap.parse_args()
    src = snapshot_download(BASE_MODEL, revision=BASE_REV)
    sd = load_file(os.path.join(src, "model.safetensors"))
    patch = load_file(a.patch)
    names = sorted({k.split("::")[0] for k in patch})
    for n in names:
        t = sd[n].clone()
        flat = t.view(-1)
        flat[patch[n + "::idx"]] = patch[n + "::val"].to(t.dtype)
        sd[n] = t
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(src):
        if f != "model.safetensors" and os.path.isfile(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), a.out)
    save_file(sd, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    print(f"replayed {len(names)} edited tensors, {sum(patch[n + '::idx'].numel() for n in names)} values")
    if a.verify:
        ref = load_file(os.path.join(a.verify, "model.safetensors"))
        assert set(ref) == set(sd), "tensor name sets differ"
        bad = [k for k in sd if not (sd[k].dtype == ref[k].dtype and torch.equal(sd[k], ref[k]))]
        if bad:
            sys.exit(f"BIT MISMATCH in {len(bad)} tensors: {bad[:5]}")
        print(f"VERIFIED: all {len(sd)} tensors torch.equal to {a.verify}")


if __name__ == "__main__":
    main()
