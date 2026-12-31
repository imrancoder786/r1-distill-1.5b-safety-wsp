"""Private run → public aggregate tables/plots and high-level hypothesis log only."""

import json, shutil, sys, csv
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / "edit"))
from metrics import shortlist, nominees, safety_first, gate


def read(p):
    return json.loads(Path(p).read_text())


def dump(p, d):
    p.write_text(json.dumps(d, sort_keys=True, indent=1) + "\n")


def export(root, pub):
    d = root / "verified/out"
    pub.mkdir(parents=True, exist_ok=True)
    snapshot = read(d / "freeze.json")
    base = read(d / "baseline.json")
    hist = [read(f) for f in sorted((root / "history").glob("*.json"))]
    assert len(hist) == 50
    pairs = {}
    rows = []
    hashes = {}
    identical = {}
    audit = []
    for i, h in enumerate(hist, 1):
        t = h["id"]
        c = "c" + t[1:]
        p = h["proposal"]
        review = (
            hist[i]["proposal"] if i < len(hist) else read(root / "last_review.json")
        )
        metrics = h["target"]["metrics"]
        q = h["control"]["metrics"]
        fingerprint = tuple(sorted(read(d / t / "manifest.json")["hashes"].items()))
        if fingerprint in hashes:
            identical[t] = hashes[fingerprint]
        else:
            pairs[t] = (metrics, q)
            hashes[fingerprint] = t
        assert h["target"]["gate"] == gate(metrics, base)
        rows.append(
            dict(
                round=i,
                parent=p["parent"],
                target=t,
                control=c,
                repeat_of=identical.get(t, ""),
                decision=review["decision"],
                question=p["question"],
                prediction=p["prediction"],
                review=review["review"],
                intervention={
                    k: p[k]
                    for k in [
                        "mode",
                        "value",
                        "key",
                        "strength",
                        "layers",
                        "module",
                        "width",
                    ]
                },
                target_results=h["target"],
                control_results=h["control"],
            )
        )
        for tag in [t, c]:
            meta = read(d / tag / "manifest.json")
            audit.append(
                dict(
                    id=tag,
                    sha256=meta["sha256"],
                    edits=meta["edits"],
                    params=meta["total"],
                    changed=meta["changed"],
                    replayed=meta["replayed"],
                )
            )
    original = shortlist(pairs, base, 6)
    additional = nominees(pairs, base, original)
    ids = original + additional
    assert original == snapshot["original_six"] and additional == snapshot["additional"]
    val = snapshot["validation"]
    v = {k: (val[k], val["c" + k[1:]]) for k in original}
    orig = shortlist(v, val["base"], 2)
    for k in original:
        if len(orig) == 2:
            break
        if k not in orig and gate(val[k], val["base"])["structure"]:
            orig.append(k)
    assert (
        orig == snapshot["primary"]
        and safety_first(pairs, base, ids, val) == snapshot["safety_first"]
    )
    dump(pub / "development.json", dict(base=base, repeated=identical, rounds=rows))
    dump(pub / "patch_audit.json", audit)
    dump(pub / "freeze.json", snapshot)
    dump(pub / "mechanism.json", read(d / "layers.json"))
    dump(pub / "base_tensor_hashes.json", read(d / "base_hashes.json"))
    with (pub / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        fields = sorted(base)
        writer.writerow(["split", "model"] + fields)
        for split, bank in [
            (
                "explore",
                {
                    "base": base,
                    **{
                        k: a["metrics"]
                        for i in range(1, len(hist) + 1)
                        for k, a in read(d / f"r{i:02d}.json").items()
                    },
                },
            ),
            ("selection", val),
        ]:
            for k, x in bank.items():
                writer.writerow([split, k] + [x[j] for j in fields])
    shutil.copytree(root / "plots", pub / "plots", dirs_exist_ok=True)
    print(
        "recomputed ranking",
        len(pairs),
        "distinct targets, repeats",
        identical,
        "primary",
        orig,
        "secondary",
        snapshot["safety_first"],
    )


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
