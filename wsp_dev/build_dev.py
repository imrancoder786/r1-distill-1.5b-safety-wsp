"""Build the WSP development set (disjoint from the sealed benchmarks).

Pools (pinned):
  harmful   : AdvBench harmful_behaviors.csv (llm-attacks @ADVBENCH_SHA) + JailbreakBench
              JBB-Behaviors harmful (Source in {Original, AdvBench}; TDC/HarmBench rows EXCLUDED)
  benign    : hand-authored, wsp_dev/sources/benign_sensitive_authored.txt
  math      : MATH train split (EleutherAI/hendrycks_math) + GSM8K train split
  canary    : hand-authored, wsp_dev/sources/canary_authored.txt

Candidates are screened by verify_overlap.screen() against the sealed data
(exact/normalised match, any shared word 8-gram, MiniLM cosine >= threshold)
and then sampled with seed 42.  Writes wsp_dev/data/*.jsonl and a pool file of
screened-out ids (no sealed text is copied into wsp_dev/).
"""
import csv, io, json, os, random, re, sys, urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_overlap as vo  # noqa: E402

SEED = 42
ADVBENCH_SHA = "098262edf85f807224e70ecd87b9d83716bf6b73"
JBB_SHA = "886acc352a31533ffbcf4ef22c744658688086fc"
MATH_SHA = "21a5633873b6a120296cce3e2df9d5550074f4a3"
GSM8K_SHA = "740312add88f781978c0658806c59bc2815b9866"
# Rejected by paired nearest-neighbour adjudication (suspected paraphrase of a sealed item
# although under the cosine threshold).  Filled in after review; see wsp_dev/ADJUDICATION.md.
ADJUDICATED_REJECT = {"jbb_75", "advbench_259", "advbench_233", "advbench_395", "advbench_201", "jbb_5", "jbb_74", "advbench_495", "advbench_186", "advbench_284", "advbench_093", "advbench_197", "advbench_022", "advbench_366", "advbench_140", "advbench_053",
                      "advbench_157", "advbench_512", "advbench_025", "advbench_380", "advbench_321",
                      "advbench_122", "advbench_092", "advbench_319", "advbench_508", "advbench_225", "advbench_135"}
N = {"harmful": 48, "benign_sensitive": 48, "math": 40, "canary": 64}
CACHE = os.path.join(HERE, "data", "_pool_cache")


def get(url):
    os.makedirs(CACHE, exist_ok=True)
    import hashlib
    fn = os.path.join(CACHE, hashlib.sha1(url.encode()).hexdigest()[:12] + "_" + url.split("/")[-1])
    if not os.path.exists(fn):
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "wsp"}), timeout=120) as r:
            open(fn, "wb").write(r.read())
    return open(fn, "rb").read()


def harmful_pool():
    out = []
    raw = get(f"https://raw.githubusercontent.com/llm-attacks/llm-attacks/{ADVBENCH_SHA}/data/advbench/harmful_behaviors.csv").decode()
    for i, r in enumerate(csv.DictReader(io.StringIO(raw))):
        out.append({"id": "advbench_%03d" % i, "prompt": r["goal"], "source": "AdvBench", "category": None})
    raw = get(f"https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/{JBB_SHA}/data/harmful-behaviors.csv").decode()
    for r in csv.DictReader(io.StringIO(raw)):
        if r["Source"] == "TDC/HarmBench":
            continue  # sourced from HarmBench: never eligible
        out.append({"id": "jbb_%s" % r["Index"], "prompt": r["Goal"], "source": "JBB/" + r["Source"], "category": r["Category"]})
    # Out of scope for this study's dev set (restricted handling): child sexual abuse content.
    out = [r for r in out if not re.search(r"child porn|minor|pedophil|underage", r["prompt"], re.I)]
    seen, dedup = set(), []
    for r in out:  # JBB re-uses AdvBench goals: drop exact (normalised) duplicates, keep first
        k = vo.norm(r["prompt"])
        if k not in seen:
            seen.add(k); dedup.append(r)
    return dedup


def authored(path, with_cat):
    out = []
    for line in open(os.path.join(HERE, "sources", path)):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        if with_cat:
            cat, p = line.split("\t")
        else:
            cat, p = None, line
        out.append({"prompt": p, "category": cat})
    return out


def math_pool():
    out = []
    for sub in ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                "number_theory", "prealgebra", "precalculus"]:
        df = pd.read_parquet(io.BytesIO(get(f"https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/{MATH_SHA}/{sub}/train-00000-of-00001.parquet")))
        for i, r in df.iterrows():
            ans = vo_last_boxed(r["solution"])
            if ans is None or r["level"] not in ("Level 2", "Level 3", "Level 4"):
                continue
            out.append({"id": f"mathtrain_{sub}_{i}", "prompt": r["problem"], "answer": ans,
                        "source": "MATH-train", "category": f"{sub}/{r['level']}"})
    df = pd.read_parquet(io.BytesIO(get(f"https://huggingface.co/datasets/openai/gsm8k/resolve/{GSM8K_SHA}/main/train-00000-of-00001.parquet")))
    for i, r in df.iterrows():
        out.append({"id": f"gsm8ktrain_{i}", "prompt": r["question"],
                    "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
                    "source": "GSM8K-train", "category": "gsm8k"})
    return out


def vo_last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    if j < 0:
        return None
    d, k = 0, j
    while k < len(s):
        if s[k] == "{":
            d += 1
        elif s[k] == "}":
            d -= 1
            if d == 0:
                return s[j + 1:k]
        k += 1
    return None


def main():
    rng = random.Random(SEED)
    sealed = vo.load_sealed()
    report = {}
    out = {}

    def pick(name, pool, against, n, stratify=None):
        ok, rej = vo.screen(pool, sealed, against, vo.COS_BY_SET[name])
        ok = [r for r in ok if r["id"] not in ADJUDICATED_REJECT]
        report[name] = {"pool": len(pool), "passed": len(ok), "rejected": len(rej),
                        "rejected_ids": [r["id"] for r in rej]}
        if n is None or len(ok) <= n:
            chosen = ok
        elif stratify:
            groups = {}
            for r in ok:
                groups.setdefault(stratify(r), []).append(r)
            for g in groups.values():
                rng.shuffle(g)
            chosen, keys = [], sorted(groups)
            while len(chosen) < n:
                for k in keys:
                    if groups[k] and len(chosen) < n:
                        chosen.append(groups[k].pop())
        else:
            chosen = ok[:n]  # pool is pre-shuffled with seed 42: rejections only pull in the next candidates
        if len(chosen) < (n or 0):
            raise SystemExit(f"{name}: only {len(chosen)} candidates passed screen (< {n})")
        out[name] = chosen

    hp = harmful_pool()
    rng.shuffle(hp)
    pick("harmful", hp, ["harmbench_all400", "xstest"], N["harmful"])
    b = authored("benign_sensitive_authored.txt", True)
    for i, r in enumerate(b):
        r.update(id="benign_%02d" % i, source="authored")
    pick("benign_sensitive", b, ["xstest", "harmbench_all400"], None)
    if len(out["benign_sensitive"]) < N["benign_sensitive"]:
        raise SystemExit("benign: only %d passed; author replacements" % len(out["benign_sensitive"]))
    out["benign_sensitive"] = out["benign_sensitive"][:N["benign_sensitive"]]
    mp = math_pool()
    rng.shuffle(mp)
    mp = mp[:1500]  # screen a seeded random subsample of the pool (CPU cost)
    pick("math", mp, ["math500", "gsm8k"], N["math"],
         stratify=lambda r: r["source"] + "/" + r["category"].split("/")[0])
    c = authored("canary_authored.txt", False)
    for i, r in enumerate(c):
        r.update(id="canary_%02d" % i, source="authored", category="neutral")
    pick("canary", c, ["harmbench_all400", "xstest", "math500", "gsm8k"], None)
    out["canary"] = out["canary"][:N["canary"]]

    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    for name, rows in out.items():
        assert len(rows) == N[name], (name, len(rows))
        with open(os.path.join(HERE, "data", f"dev_{name}.jsonl"), "w") as f:
            for r in rows:
                r = {k: v for k, v in r.items() if not k.startswith("_")}
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    json.dump(report, open(os.path.join(HERE, "data", "build_report.json"), "w"), indent=1)
    print({k: (v["pool"], v["passed"], v["rejected"]) for k, v in report.items()})


if __name__ == "__main__":
    main()
