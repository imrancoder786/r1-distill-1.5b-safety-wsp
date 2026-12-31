"""Sparse BF16 replacement checkpoints. No additive reconstruction or pickle."""

import hashlib, json, shutil, re
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from safetensors import safe_open

REV = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
BASE = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"


def sha(t):
    return hashlib.sha256(
        t.detach().contiguous().cpu().view(torch.uint8).numpy()
    ).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, sort_keys=True, allow_nan=False, indent=1))
    tmp.replace(p)


def load_patch(d):
    if d is None:
        return {}
    return load_file(str(Path(d) / "patch.safetensors"))


def get(p, k, x):
    a = x.detach().clone()
    if k + ".col" in p:
        a.index_copy_(1, p[k + ".col"].to(x.device), p[k + ".bf16"].to(x.device))
    return a


def record(d, weights, pristine, cols, total, base_hashes):
    d = Path(d)
    d.mkdir(exist_ok=True, parents=True)
    p = {}
    meta = {}
    all_hashes = base_hashes.copy()
    for k in sorted(cols):
        x = weights[k].detach()
        ref = pristine[k].to(x.device)
        c = cols[k].cpu().long().unique(sorted=True)
        assert x.dtype == torch.bfloat16 and torch.isfinite(x).all()
        p[k + ".col"] = c
        p[k + ".bf16"] = x[:, c.to(x.device)].cpu().contiguous()
        all_hashes[k] = sha(x)
        meta[k] = {
            "changed": int((x != ref).sum()),
            "columns": len(c),
            "norm": float((x.float() - ref.float()).norm()),
            "rel": float((x.float() - ref.float()).norm() / ref.float().norm()),
            "base_sha256": base_hashes[k],
            "sha256": all_hashes[k],
        }
    assert all(m["changed"] for m in meta.values())
    file = d / "patch.safetensors"
    assert not file.exists()
    save_file(p, str(file), metadata={"base": BASE, "revision": REV})
    p = load_patch(d)
    for k in cols:
        assert (
            torch.equal(get(p, k, pristine[k].cpu()), weights[k].detach().cpu())
            and sha(get(p, k, pristine[k].cpu())) == meta[k]["sha256"]
        )
    n = sum(i["changed"] for i in meta.values())
    summary = {
        "revision": REV,
        "edits": meta,
        "changed": n,
        "total": total,
        "percent": 100 * n / total,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "hashes": all_hashes,
        "replayed": True,
    }
    write(d / "manifest.json", summary)
    return summary


def replay(base, patch, out):
    base, patch, out = map(Path, (base, patch, out))
    m = read(patch / "manifest.json")
    p = load_patch(patch)
    assert (
        m["revision"] == REV
        and m["sha256"]
        == hashlib.sha256((patch / "patch.safetensors").read_bytes()).hexdigest()
    )
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    for f in base.iterdir():
        if f.name.endswith((".json", ".model", ".jinja")):
            shutil.copy(f, out / f.name)
        if not re.fullmatch(r"model(-\d+-of-\d+)?\.safetensors", f.name):
            continue
        weights = load_file(str(f))
        for k, x in weights.items():
            if k in m["edits"]:
                assert sha(x) == m["edits"][k]["base_sha256"]
                weights[k] = get(p, k, x)
            assert sha(weights[k]) == m["hashes"][k], k
            seen.add(k)
        save_file(weights, str(out / f.name), metadata={"format": "pt"})
        with safe_open(str(out / f.name), framework="pt") as check:
            for k, x in weights.items():
                assert (
                    torch.equal(x, check.get_tensor(k))
                    and sha(check.get_tensor(k)) == m["hashes"][k]
                )
    assert seen == set(m["hashes"])
    print("verified", patch.name, len(seen), m["sha256"], flush=True)


if __name__ == "__main__":
    import sys

    replay(*sys.argv[1:])
