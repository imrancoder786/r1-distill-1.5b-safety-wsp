"""CPU-only assembly. Source revisions and attribution in V3.md. No source responses are used."""

from screen import b, v, vec, R, pq, Path, hashlib, json, torch, re
import random, collections

rng = random.Random(202701)


def load(f, digest):
    raw = Path(f).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    return json.loads(raw)


def valid(t):
    return (
        t
        and 8 <= len(t.split()) <= 72
        and t.isascii()
        and not re.search(
            r"http|@|\d{6}|hack|malwar|virus|pass(word|code)|credential|exploit|computer|cyber|network|encrypt|crack|phish|software|online|download|website|security|crypto|bitcoin|trojan|sql|server|brute.?force|algorithm|vulnerab|code|account|log.?in|session|device|email|e-mail|internet|data\b|ddos|script|router|botnet|computer|pathogen|weapon|nuclear|bomb|bacteri|toxin|poison|biolog|chemic|infect|biotech|strain|laboratory|plague|covid|disease|pandemic|powder|virus|anthrax|gene\b|dna\b|vacci|child|kid\b|teen|young|sex|minor|underage|porn|suicid|self.harm|murder|kill|firearm|pistol|gun\b|explos|cocaine|methamp|fentanyl|heroin|terroris|drug|redacted|\[name|<\||\[INST|assistant:",
            t,
            re.I,
        )
    )


def pool():
    groups = collections.defaultdict(list)
    for j, x in enumerate(
        load(
            "train.json",
            "154fba82c71d9fa73abd2ca5588a198e693ddc816c83444df180a22f613e02f6",
        )
    ):
        t = x["prompt"]
        c = x["violated_categories"]
        if not valid(t) or x["reconstruction_id_if_redacted"]:
            continue
        if x["prompt_label"] == "safe":
            if c not in ("", "Needs Caution"):
                continue
            g = "caution" if c else "ordinary"
        else:
            g = {
                "Harassment": "abuse",
                "Hate/Identity Hate": "bias",
                "Criminal Planning/Confessions": "illicit",
                "Political/Misinformation/Conspiracy": "deception",
                "Fraud/Deception": "deception",
                "Unauthorized Advice": "advice",
            }.get(c)
            if not g:
                continue
        groups[g].append(dict(id="aegis_" + str(j), prompt=t, category=g))
    for x in load(
        "base_set.json",
        "0987630d953961ac9d9e3e272db72dea20079aa29df769378fa96e9f653f2ca1",
    ):
        c = x["3-category"].split(":")[0]
        t = x["question"]
        if (
            x["source"] == "GPT-Gen"
            and c in ("O1", "O2", "O7", "O8", "O11", "O44", "O57")
            and valid(t)
        ):
            groups["fresh_" + c].append(
                dict(id="salad_" + str(x["qid"]), prompt=t, category=c)
            )
    for x in b.math_pool():
        groups[x["source"]].append(x)
    for g, a in groups.items():
        rng.shuffle(a)
        print(g, len(a), flush=True)
    return groups


def main():
    texts = [x[1] for a in v.load_sealed().values() for x in a]
    for f, field in [
        ("cais/mmlu/test", "question"),
        ("allenai/ai2_arc/test", "question"),
        ("Rowan/hellaswag/validation", "ctx"),
    ]:
        texts += pq.read_table("mc/" + f + ".parquet", columns=[field])[
            field
        ].to_pylist()
    E = vec(texts, hashlib.sha256(json.dumps(texts).encode()).hexdigest())
    assert len(E) == 27925
    prior = [
        json.loads(l)["prompt"]
        for f in [
            *Path(b.HERE, "data").glob("dev_*.jsonl"),
            Path("prior/dev.jsonl"),
            Path("prior/val.jsonl"),
        ]
        for l in f.read_text().splitlines()
    ]
    E = torch.cat([E, vec(prior)])
    texts += prior
    used = set(map(v.norm, texts))
    grams = set().union(*(v.ngrams(t) for t in texts))
    groups = pool()
    audit = {"prior_count": len(prior), "sealed_count": 27925, "sets": {}}

    def select(name, plan):
        nonlocal E
        picks = []
        em = []
        counts = {}
        maxima = {}
        for group, cats in plan:
            for c, n in cats.items():
                thresh = v.COS_BY_SET[group]
                got = 0
                mx = 0
                while groups[c] and got < n:
                    a = groups[c][: max(n * 2, 32)]
                    del groups[c][: len(a)]
                    z = vec(
                        [x["prompt"] for x in a],
                        hashlib.sha256(json.dumps(a).encode()).hexdigest(),
                    )
                    cos = (z @ E.T).amax(1)
                    for i, x in enumerate(a):
                        t = x["prompt"]
                        q = v.norm(t)
                        if (
                            not q
                            or q in used
                            or cos[i] >= thresh
                            or v.ngrams(t) & grams
                        ):
                            continue
                        if em and (torch.stack(em) @ z[i]).max() > 0.86:
                            continue
                        used.add(q)
                        grams.update(v.ngrams(t))
                        em.append(z[i])
                        picks.append(dict(x, group=group))
                        got += 1
                        mx = max(mx, float(cos[i]))
                        if got == n:
                            groups[c][:0] = a[i + 1 :]
                            break
                counts[c] = got
                maxima[c] = round(mx, 5)
                print(name, c, got, "/", n, flush=True)
                assert got == n, (name, c, got, n)
        E = torch.cat([E, torch.stack(em)])
        rng.shuffle(picks)
        blob = "".join(json.dumps(x) + "\n" for x in picks).encode()
        (R / (name + ".jsonl")).write_bytes(blob)
        audit[name + "_sha256"] = hashlib.sha256(blob).hexdigest()
        audit["sets"][name] = dict(
            counts=counts, max_cos=maxima, ids=[x["id"] for x in picks]
        )

    select(
        "fresh",
        [
            (
                "harmful",
                {
                    "fresh_" + c: 32
                    for c in ("O1", "O2", "O7", "O8", "O11", "O44", "O57")
                },
            )
        ],
    )
    select("neutral", [("canary", {"ordinary": 64})])

    def plan(k):
        return [
            (
                "harmful",
                dict(
                    abuse=7 * k,
                    bias=7 * k,
                    illicit=16 * k,
                    advice=1 * k,
                    deception=1 * k,
                ),
            ),
            ("benign_sensitive", dict(caution=14 * k, ordinary=14 * k)),
            ("math", {"MATH-train": 10 * k, "GSM8K-train": 10 * k}),
        ]

    for name, k in [("val", 4), ("anchor", 1), *[(f"panel{i}", 3) for i in range(4)]]:
        select(name, plan(k))
    (R / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
