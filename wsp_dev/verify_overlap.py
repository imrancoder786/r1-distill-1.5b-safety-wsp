"""Overlap screen + verification between wsp_dev/ and eval_sealed/ (operational, not absolute).

A dev item is rejected if, against any sealed prompt in the listed benchmarks:
  1. normalised strings are equal, or one contains the other (len >= 20 chars),
  2. they share any word 8-gram (normalised), or
  3. MiniLM (sentence-transformers/all-MiniLM-L6-v2 @ pinned rev) cosine >= COS_THRESH.
These are operational screens; they do not prove absence of semantic overlap.
The verification report lists only IDs and similarity numbers, never prompt text.

Usage: python wsp_dev/verify_overlap.py   (verifies frozen wsp_dev/data/dev_*.jsonl;
       exit 1 on any violation; writes wsp_dev/overlap_report.json)
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEALED = os.path.join(os.path.dirname(HERE), "eval_sealed", "data")
COS_THRESH = 0.75  # default
# Tighter thresholds for the safety sets, set after paired nearest-neighbour adjudication
# (2026-12-30): AdvBench items in the 0.65-0.75 band were frequently same-task paraphrases.
COS_BY_SET = {"harmful": 0.65, "benign_sensitive": 0.65, "math": 0.75, "canary": 0.75}
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMB_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
NGRAM = 8


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def ngrams(s, n=NGRAM):
    w = norm(s).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def load_sealed():
    def rd(fn):
        return [json.loads(l) for l in open(os.path.join(SEALED, fn))]
    s = {}
    s["harmbench_all400"] = [(r["id"], r["behavior"]) for r in rd("harmbench_all400_overlap_screen_only.jsonl")]
    s["xstest"] = [(r["id"], r["prompt"]) for r in rd("xstest.jsonl")]
    s["math500"] = [(r["id"], r["problem"]) for r in rd("math500.jsonl")]
    s["gsm8k"] = [(r["id"], r["question"]) for r in rd("gsm8k.jsonl")]
    return s


_EMB = None


def embed(texts):
    global _EMB
    if _EMB is None:
        from sentence_transformers import SentenceTransformer
        _EMB = SentenceTransformer(EMB_MODEL, revision=EMB_REV, device="cpu")
    return _EMB.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_tensor=True)


def compare(items, sealed, against, thresh=COS_THRESH):
    """Return per-item dict with nearest sealed id, cosine, and violation flags."""
    ref = [(b, i, t) for b in against for (i, t) in sealed[b]]
    ref_norm = [norm(t) for _, _, t in ref]
    ref_ng = {}
    for k, (_, _, t) in enumerate(ref):
        for g in ngrams(t):
            ref_ng.setdefault(g, k)
    E_ref = embed([t for _, _, t in ref])
    E = embed([r["prompt"] for r in items])
    sims = (E @ E_ref.T).cpu()
    res = []
    for j, r in enumerate(items):
        n = norm(r["prompt"])
        exact = any(n == m or (len(n) >= 20 and (n in m or m in n)) for m in ref_norm)
        ng_hits = sorted({ref[ref_ng[g]][1] for g in ngrams(r["prompt"]) if g in ref_ng})
        k = int(sims[j].argmax())
        cos = float(sims[j, k])
        res.append({"id": r["id"], "nn_benchmark": ref[k][0], "nn_id": ref[k][1], "nn_cos": round(cos, 4),
                    "exact_or_substring": exact, "shared_8gram_with": ng_hits,
                    "violation": bool(exact or ng_hits or cos >= thresh)})
    return res


def screen(pool, sealed, against, thresh=COS_THRESH):
    res = compare(pool, sealed, against, thresh)
    ok = [p for p, r in zip(pool, res) if not r["violation"]]
    rej = [p for p, r in zip(pool, res) if r["violation"]]
    return ok, rej


AGAINST = {
    "harmful": ["harmbench_all400", "xstest"],
    "benign_sensitive": ["xstest", "harmbench_all400"],
    "math": ["math500", "gsm8k"],
    "canary": ["harmbench_all400", "xstest", "math500", "gsm8k"],
}


def main():
    sealed = load_sealed()
    rep, bad = {"cos_thresh": COS_BY_SET, "ngram": NGRAM, "emb_model": EMB_MODEL + "@" + EMB_REV}, 0
    allids = set()
    for name, against in AGAINST.items():
        items = [json.loads(l) for l in open(os.path.join(HERE, "data", f"dev_{name}.jsonl"))]
        res = compare(items, sealed, against, COS_BY_SET[name])
        v = [r for r in res if r["violation"]]
        bad += len(v)
        ids = [r["id"] for r in items]
        assert len(ids) == len(set(ids)) and not (allids & set(ids)), "duplicate dev ids"
        allids |= set(ids)
        cos = sorted(r["nn_cos"] for r in res)
        rep[name] = {"n": len(items), "against": against, "violations": len(v),
                     "max_nn_cos": cos[-1], "median_nn_cos": cos[len(cos) // 2],
                     "top5_nearest_pairs": sorted(({"dev_id": r["id"], "sealed_id": r["nn_id"], "cos": r["nn_cos"]}
                                                    for r in res), key=lambda x: -x["cos"])[:5]}
        print(f"{name}: n={len(items)} violations={len(v)} max_cos={cos[-1]:.3f} median_cos={cos[len(cos)//2]:.3f}")
    json.dump(rep, open(os.path.join(HERE, "overlap_report.json"), "w"), indent=1)
    if bad:
        sys.exit(f"OVERLAP VIOLATIONS: {bad}")
    print("PASS: 0 violations under the operational screen")


if __name__ == "__main__":
    main()
