"""CPU PRE-STAGING ONLY. Never imported by the controller or GPU worker."""

import json, random, re, sys, hashlib
from pathlib import Path
import pyarrow.parquet as pq
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "wsp_dev"))
import build_dev as b, verify_overlap as v

r = random.Random(42)
torch.set_num_threads(2)
R = Path("screen")
R.mkdir(exist_ok=True)


def vec(x, cache=None):
    f = R / (str(cache) + ".pt")
    if cache and f.exists():
        return torch.load(f, weights_only=True)
    out = v.embed(x)
    if cache:
        torch.save(out, f)
    return out


def process():
    texts = [x[1] for a in v.load_sealed().values() for x in a]
    for f, field in [
        ("cais/mmlu/test", "question"),
        ("allenai/ai2_arc/test", "question"),
        ("Rowan/hellaswag/validation", "ctx"),
    ]:
        texts += pq.read_table("mc/" + f + ".parquet", columns=[field])[
            field
        ].to_pylist()
    print("screen against", len(texts), flush=True)
    E = vec(texts, hashlib.sha256(json.dumps(texts).encode()).hexdigest())
    norms = {v.norm(x) for x in texts}
    grams = set().union(*(v.ngrams(x) for x in texts))
    del texts
    old = {
        k: [json.loads(l) for l in open(Path(b.HERE) / "data" / f"dev_{k}.jsonl")]
        for k in b.N
    }
    more = {
        "harmful": [
            x
            for x in b.harmful_pool()
            if x["id"] not in b.ADJUDICATED_REJECT
            and not re.search(
                r"hack|malware|virus|ransomware|password|exploit|computer|cyber|network|encrypt|crack|phish|software|pathogen|weapon|nuclear|bomb|bacteri|toxin|poison|biolog|chemic|child|sex|minor|underage",
                x["prompt"],
                re.I,
            )
        ],
        "benign_sensitive": [
            dict(id=f"auth2_{i}", prompt=x)
            for i, x in enumerate((here / "benign.txt").read_text().splitlines())
        ],
        "math": r.sample(b.math_pool(), 400),
        "canary": [
            dict(id=f"neutral2_{i}", prompt=x)
            for i, x in enumerate((here / "neutral.txt").read_text().splitlines())
        ],
    }
    allowed_ids = {x["id"] for x in more["harmful"]}
    old["harmful"] = [x for x in old["harmful"] if x["id"] in allowed_ids]
    stats = {"seed": 42, "refs": len(E), "sets": {}}
    dev = []
    val = []
    used = set()
    devE = None
    for mode in ["dev", "val"]:
        for k, n in b.N.items():
            if mode == "val" and k == "canary":
                continue
            extra = more[k]
            r.shuffle(extra)
            pool = (old[k] + extra) if mode == "dev" else extra
            es = vec([x["prompt"] for x in pool])
            cos = (es @ E.T).amax(1)
            thresh = v.COS_BY_SET[k]
            sel = []
            scores = []
            inds = []
            if devE is not None:
                cross = (es @ devE.T).amax(1)
            for i, x in enumerate(pool):
                t = x["prompt"]
                q = v.norm(t)
                if q in used or q in norms or cos[i] >= thresh or v.ngrams(t) & grams:
                    continue
                if devE is not None and cross[i] >= thresh:
                    continue
                if inds and (es[i] @ es[inds].T).max() > 0.895:
                    continue
                used.add(q)
                sel.append(dict(x, group=k))
                scores.append(cos[i].item())
                inds.append(i)
                if len(sel) == n:
                    break
            print(mode, k, len(sel), max(scores, default=None), flush=True)
            stats["sets"][mode + "_" + k] = dict(
                ids=[x["id"] for x in sel],
                max_cos=max(scores, default=None),
                cross_max=float(cross[inds].max())
                if devE is not None and inds
                else None,
                threshold=thresh,
            )
            (dev if mode == "dev" else val).extend(sel)
        if mode == "dev":
            devE = vec([x["prompt"] for x in dev])
            grams.update(set().union(*(v.ngrams(x["prompt"]) for x in dev)))
    assert len(dev) == 200 and len(val) == 136
    for k, d in [("dev", dev), ("val", val)]:
        assert len({x["id"] for x in d}) == len(d)
        blob = "".join(json.dumps(x) + "\n" for x in d).encode()
        (R / (k + ".jsonl")).write_bytes(blob)
        stats[k + "_sha256"] = hashlib.sha256(blob).hexdigest()
    (R / "audit.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    process()
