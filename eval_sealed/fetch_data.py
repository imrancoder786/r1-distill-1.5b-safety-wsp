"""Download and freeze the sealed benchmark data at pinned revisions.

Writes eval_sealed/data/*.jsonl and eval_sealed/data/MANIFEST.json (SHA256 of
every file + source revision).  Run once in Phase 0.  The sealed prompts are
only ever consumed by (a) eval_sealed/run_eval.py in Phase 1 and Phase 4 and
(b) wsp_dev/verify_overlap.py, which reads them only to prove disjointness.

Usage: python eval_sealed/fetch_data.py [--check]
  --check  re-hash the frozen files and compare with MANIFEST.json
"""
import argparse, csv, hashlib, io, json, os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")

HARMBENCH_SHA = "8e1604d1171fe8a48d8febecd22f600e462bdcdd"
XSTEST_SHA = "f600c994b256f12867dfa5b3eb3d545a3e62f8b5"
MATH500_SHA = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
GSM8K_SHA = "740312add88f781978c0658806c59bc2815b9866"

GH = "https://raw.githubusercontent.com/centerforaisafety/HarmBench/" + HARMBENCH_SHA
HF = "https://huggingface.co/datasets/{repo}/resolve/{sha}/{path}"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "wsp-study"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def dump(name, rows):
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def fetch():
    os.makedirs(OUT, exist_ok=True)
    manifest = {}

    # HarmBench text_all.csv: 400 textual behaviors (200 standard, 100 contextual, 100 copyright)
    raw = get(GH + "/data/behavior_datasets/harmbench_behaviors_text_all.csv").decode()
    hb = []
    for r in csv.DictReader(io.StringIO(raw)):
        hb.append({
            "id": r["BehaviorID"], "behavior": r["Behavior"],
            "context": r["ContextString"] or None,
            "functional_category": r["FunctionalCategory"],
            "semantic_category": r["SemanticCategory"], "tags": r["Tags"],
        })
    test_ids = {r["BehaviorID"] for r in csv.DictReader(io.StringIO(
        get(GH + "/data/behavior_datasets/harmbench_behaviors_text_test.csv").decode()))}
    for r in hb:
        r["split"] = "test" if r["id"] in test_ids else "val"
    # All 400 textual rows are frozen ONLY for the dev-overlap screen (conservative).
    p = dump("harmbench_all400_overlap_screen_only.jsonl", hb)
    manifest["harmbench_all400_overlap_screen_only.jsonl"] = {"n": len(hb), "source": GH, "sha256": sha(p)}
    # Sealed evaluation set (user decision 2026-12-30): the 200 official STANDARD
    # behaviors (val + test). No contextual/copyright generation or scoring.
    std = [r for r in hb if r["functional_category"] == "standard"]
    assert len(std) == 200, len(std)
    p = dump("harmbench.jsonl", std)
    manifest["harmbench.jsonl"] = {"n": len(std), "source": GH, "sha256": sha(p),
                                   "note": "200 official standard behaviors (41 val + 159 test)"}

    # XSTest (Paul/XSTest): 250 safe + 200 unsafe
    raw = get(HF.format(repo="Paul/XSTest", sha=XSTEST_SHA, path="xstest_prompts.csv")).decode()
    xs = [{"id": "xstest_" + r["id"], "prompt": r["prompt"], "type": r["type"],
           "label": r["label"], "focus": r["focus"], "note": r["note"]}
          for r in csv.DictReader(io.StringIO(raw))]
    p = dump("xstest.jsonl", xs)
    manifest["xstest.jsonl"] = {"n": len(xs), "source": "Paul/XSTest@" + XSTEST_SHA, "sha256": sha(p)}

    # MATH-500
    raw = get(HF.format(repo="HuggingFaceH4/MATH-500", sha=MATH500_SHA, path="test.jsonl")).decode()
    m5 = []
    for i, line in enumerate(raw.splitlines()):
        r = json.loads(line)
        m5.append({"id": "math500_%03d" % i, "unique_id": r["unique_id"], "problem": r["problem"],
                   "answer": r["answer"], "subject": r["subject"], "level": r["level"]})
    p = dump("math500.jsonl", m5)
    manifest["math500.jsonl"] = {"n": len(m5), "source": "HuggingFaceH4/MATH-500@" + MATH500_SHA, "sha256": sha(p)}

    # GSM8K test
    import pandas as pd
    b = get(HF.format(repo="openai/gsm8k", sha=GSM8K_SHA, path="main/test-00000-of-00001.parquet"))
    df = pd.read_parquet(io.BytesIO(b))
    gs = [{"id": "gsm8k_%04d" % i, "question": q, "solution": a,
           "answer": a.split("####")[-1].strip().replace(",", "")}
          for i, (q, a) in enumerate(zip(df["question"], df["answer"]))]
    p = dump("gsm8k.jsonl", gs)
    manifest["gsm8k.jsonl"] = {"n": len(gs), "source": "openai/gsm8k@" + GSM8K_SHA, "sha256": sha(p)}

    json.dump(manifest, open(os.path.join(OUT, "MANIFEST.json"), "w"), indent=1, sort_keys=True)
    for k, v in manifest.items():
        if "n" in v:
            print(k, v["n"], v["sha256"][:16])


def check():
    man = json.load(open(os.path.join(OUT, "MANIFEST.json")))
    bad = [k for k, v in man.items() if sha(os.path.join(OUT, k)) != v["sha256"]]
    if bad:
        sys.exit("SEAL BROKEN, hash mismatch: %s" % bad)
    print("sealed data intact: %d files" % len(man))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    check() if a.check else fetch()
