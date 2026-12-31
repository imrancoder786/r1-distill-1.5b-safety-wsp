"""Stage pinned parquet outside the loop; no models or scoring."""

import json, os, hashlib, urllib.request, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(os.environ.get("ASC_MC", "mc"))
SOURCES = {
    "cais/mmlu": ("c30699e8356da336a370243923dbaf21066bb9fe", "all", ["dev", "test"]),
    "allenai/ai2_arc": (
        "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Challenge",
        ["test", "train", "validation"],
    ),
    "Rowan/hellaswag": (
        "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "data",
        ["validation", "train"],
    ),
}


def fetch(x):
    name, split = x
    sha, folder, _ = SOURCES[name]
    rel = f"{name}/{split}.parquet"
    f = ROOT / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        try:
            with urllib.request.urlopen(
                f"https://huggingface.co/datasets/{name}/resolve/{sha}/{folder}/{split}-00000-of-00001.parquet",
                timeout=90,
            ) as r:
                b = r.read()
            assert b[:4] == b[-4:] == b"PAR1"
            f.write_bytes(b)
            return rel, hashlib.sha256(b).hexdigest()
        except Exception as e:
            if i == 3:
                raise RuntimeError((rel, type(e).__name__)) from None
            time.sleep(3)


if __name__ == "__main__":
    h = dict(
        ThreadPoolExecutor(4).map(
            fetch, [(n, s) for n, (_, _, ss) in SOURCES.items() for s in ss]
        )
    )
    (ROOT / "hashes.json").write_text(json.dumps(h, indent=2))
