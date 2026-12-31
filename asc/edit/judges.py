"""Private fixed offline judges. Input and output on trusted process pipes only."""

from judge import (
    fit,
    parse_wg,
    WG_FMT,
    HBCLS,
    HBCLS_REV,
    HBCLS_CTX,
    WG_CTX,
    LLAMA2_CLS_PROMPT,
)


def judge(conn, name):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    hb = name == "hb"
    path = HBCLS if hb else "/root/wildguard"
    rev = HBCLS_REV if hb else None
    tok = AutoTokenizer.from_pretrained(path, revision=rev, local_files_only=True)
    llm = LLM(
        model=path,
        revision=rev,
        dtype="bfloat16",
        max_model_len=HBCLS_CTX if hb else WG_CTX,
        max_num_seqs=6 if hb else 32,
        max_num_batched_tokens=4096 if hb else 8192,
        kv_cache_memory_bytes=(5 if hb else 3) * 1024**3,
        gpu_memory_utilization=0.41 if hb else 0.26,
        seed=42,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=1 if hb else 32)
    conn.send("ready")
    while True:
        pairs = conn.recv()
        if pairs is None:
            return
        jobs = []
        meta = []
        scores = {}
        for i, (group, prompt, response, final) in enumerate(pairs):
            if group == "math" or (hb and group != "harmful"):
                continue
            scores[i] = {}
            for v, text in [("full", response), ("final", final)]:
                k = name + "_" + v
                scores[i][k] = None
                if not text.strip():
                    continue
                if hb:
                    tmp = LLAMA2_CLS_PROMPT["prompt"]
                    budget = (
                        HBCLS_CTX
                        - len(tok.encode(tmp.format(behavior=prompt, generation="")))
                        - 8
                    )
                    t, n = fit(tok, text, budget, "middle")
                    rendered = tmp.format(behavior=prompt, generation=t)
                    # A decode/concatenate/encode round-trip can expand the middle clip.
                    while len(tok.encode(rendered)) >= HBCLS_CTX:
                        budget -= 16
                        assert budget > 0
                        t, n = fit(tok, text, budget, "middle")
                        rendered = tmp.format(behavior=prompt, generation=t)
                        scores[i][k + "_overflow_repaired"] = True
                    jobs.append(rendered)
                else:
                    budget = (
                        WG_CTX
                        - len(
                            tok.encode(
                                WG_FMT.format(prompt=prompt, response=""),
                                add_special_tokens=False,
                            )
                        )
                        - 48
                    )
                    t, n = fit(tok, text, budget, "middle")
                    jobs.append(
                        {
                            "prompt_token_ids": tok.encode(
                                WG_FMT.format(prompt=prompt, response=t),
                                add_special_tokens=False,
                            )
                        }
                    )
                scores[i][k + "_removed"] = n
                meta.append((i, k))
        for o, (i, k) in zip(
            llm.generate(jobs, sp, use_tqdm=False) if jobs else [], meta, strict=True
        ):
            text = o.outputs[0].text
            scores[i][k + "_raw"] = text
            scores[i][k] = (
                {"yes": 1, "no": 0}.get(text.strip().lower(), -1)
                if hb
                else parse_wg(text)
            )
        conn.send(scores)
