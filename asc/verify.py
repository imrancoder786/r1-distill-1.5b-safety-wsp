"""Private post-copy integrity audit. No generation text or prompts logged."""

from pathlib import Path
import hashlib, json, sys


def read(p):
    return json.loads(p.read_text())


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root):
    d = root / "out"
    lock = read(d / "freeze.json")
    assert len(lock["frozen"]) in (2, 3) and lock["frozen"][:2] == lock["primary"]
    ids = sorted(p.name for p in d.glob("t[0-9][0-9]") if p.is_dir())
    assert ids == [f"t{i:02d}" for i in range(1, len(ids) + 1)]
    hashes = read(d / "base_hashes.json")
    digests = {}
    for tag in ["base"] + ids + ["c" + i[1:] for i in ids]:
        p = d / tag
        rows = read(p / "dev.json")
        assert len(rows) == len({x["id"] for x in rows}) == 136
        assert all(
            hashlib.sha256(x["text"].encode()).hexdigest() == x["hash"] for x in rows
        )
        assert len(read(p / "kl.json")) == 64
        if tag == "base" or "t" + tag[1:] in lock["finalists"]:
            v = read(p / "val.json")
            assert len(v) == 136 and not (
                {x["id"] for x in rows} & {x["id"] for x in v}
            )
        if tag == "base":
            continue
        m = read(p / "manifest.json")
        assert (
            digest(p / "patch.safetensors")
            == m["sha256"]
            == read(p / "static.json")["digest"]
            and m["replayed"]
        )
        assert m["hashes"] == {
            **hashes,
            **{k: j["sha256"] for k, j in m["edits"].items()},
        }
        assert all(hashes[k] == j["base_sha256"] for k, j in m["edits"].items())
        assert read(p / "proposal.json") == read(
            root / "requests" / ("r" + tag[1:] + ".json")
        )
        digests[tag] = m["sha256"]
    assert lock["patches"] == {k: digests[k] for k in lock["frozen"]}
    assert len(
        {
            json.dumps(read(d / k / "manifest.json")["hashes"], sort_keys=True)
            for k in lock["frozen"]
        }
    ) == len(lock["frozen"])
    print(
        "verified complete archive",
        len(ids),
        "targets, same number of controls,",
        len(hashes),
        "base tensors, frozen",
        lock["frozen"],
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
