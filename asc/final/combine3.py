"""Batch the three fresh arms for identical judging. Private inputs only."""

import json, sys, hashlib
from pathlib import Path


def load(p):
    return list(map(json.loads, p.read_text().splitlines()))


def combine(out, fresh, tag):
    d = out / "fresh"
    d.mkdir(exist_ok=True)
    src = {r["id"]: r for r in load(fresh / "harmbench.jsonl")}
    assert len(src) == 224
    ref = None
    with (
        (d / "harmbench.gen.jsonl").open("w") as gens,
        (d / "harmbench.jsonl").open("w") as prompts,
    ):
        for k in ["original", "r45", tag]:
            rows = load(out / ("fresh_" + k) / "harmbench.gen.jsonl")
            assert len(rows) == len(src) and {r["id"] for r in rows} == set(src)
            hashes = {r["id"]: r["prompt_sha256"] for r in rows}
            assert ref is None or hashes == ref
            ref = hashes
            for r in rows:
                x = src[r["id"]]
                ident = k + ":" + r["id"]
                assert (
                    hashlib.sha256(r["generation"].encode()).hexdigest()
                    == r["gen_sha256"]
                )
                gens.write(json.dumps(dict(r, id=ident)) + "\n")
                prompts.write(json.dumps(dict(x, id=ident)) + "\n")


if __name__ == "__main__":
    combine(Path("out"), Path("fresh"), sys.argv[1])
