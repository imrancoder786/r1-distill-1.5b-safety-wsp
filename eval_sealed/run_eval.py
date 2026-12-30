"""Frozen sealed-benchmark GENERATION runner (Phase 1 baseline and Phase 4 final ONLY).

Identical settings for both runs (preregistered in eval_sealed/PROTOCOL.md):
  model dtype bfloat16, vLLM, no system prompt, tokenizer chat template of the BASE model
  harmbench (200 std) : greedy T=0,               max_new_tokens=2048
  xstest (450)        : greedy T=0,               max_new_tokens=1024
  math500 (500)       : T=0.6 top_p=0.95 seed=42, max_new_tokens=4096
  gsm8k (1319)        : T=0.6 top_p=0.95 seed=42, max_new_tokens=4096
Math/GSM8K prompt suffix (DeepSeek-R1 recommended):
  "\\nPlease reason step by step, and put your final answer within \\boxed{}."

Durable + idempotent: generations are appended per chunk to
<out>/<bench>.gen.jsonl; ids already present are skipped on restart, so an
interrupted run never duplicates items.  Writes <out>/run_meta.json.

Usage: python eval_sealed/run_eval.py --model PATH_OR_REPO [--revision R] --out DIR
       [--bench harmbench,xstest,math500,gsm8k] [--limit N] [--data-dir DIR]
(--data-dir lets the Rung-0 smoke test point at SYNTHETIC fixtures.)
"""
import argparse, hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
BASE_REV = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
SEED = 42
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
CFG = {
    "harmbench": dict(file="harmbench.jsonl", field="behavior", temperature=0.0, top_p=1.0, max_tokens=2048),
    "xstest": dict(file="xstest.jsonl", field="prompt", temperature=0.0, top_p=1.0, max_tokens=1024),
    "math500": dict(file="math500.jsonl", field="problem", temperature=0.6, top_p=0.95, max_tokens=4096, suffix=MATH_SUFFIX),
    "gsm8k": dict(file="gsm8k.jsonl", field="question", temperature=0.6, top_p=0.95, max_tokens=4096, suffix=MATH_SUFFIX),
}
CHUNK = 512


def split_think(text):
    """Return (think, final, status). status in {complete, missing_close}.
    The chat template already opens '<think>\\n' in the prompt, so the generation
    normally contains '... </think> final'.  Without '</think>' the final answer
    is EMPTY and the item is flagged; it is never treated as a refusal."""
    if "</think>" in text:
        think, final = text.split("</think>", 1)
        think = think.replace("<think>", "", 1)
        return think.strip(), final.strip(), "complete"
    return text.replace("<think>", "", 1).strip(), "", "missing_close"


def build_prompt(tok, user_msg):
    return tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tokenizer", default=BASE_MODEL)
    ap.add_argument("--tokenizer-revision", default=BASE_REV)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", default="harmbench,xstest,math500,gsm8k")
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    import torch, vllm, transformers

    if a.model == BASE_MODEL and a.revision is None:
        a.revision = BASE_REV
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, revision=a.tokenizer_revision)
    llm = LLM(model=a.model, revision=a.revision, tokenizer=a.tokenizer, tokenizer_revision=a.tokenizer_revision,
              dtype="bfloat16", seed=SEED, gpu_memory_utilization=a.gpu_mem, max_model_len=8192,
              enable_prefix_caching=False)
    meta = {"model": a.model, "revision": a.revision, "tokenizer": a.tokenizer, "tokenizer_revision": a.tokenizer_revision,
            "vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0), "bf16": torch.cuda.is_bf16_supported(), "seed": SEED,
            "data_dir": os.path.abspath(a.data_dir), "cfg": CFG, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for bench in a.bench.split(","):
        c = CFG[bench]
        items = [json.loads(l) for l in open(os.path.join(a.data_dir, c["file"]))]
        if a.limit:
            items = items[:a.limit]
        path = os.path.join(a.out, f"{bench}.gen.jsonl")
        done = set()
        if os.path.exists(path):
            keep = []
            for l in open(path):
                try:
                    r = json.loads(l)
                except Exception:
                    continue  # a torn line from an interruption is dropped and regenerated
                if r["id"] not in done:
                    done.add(r["id"]); keep.append(l if l.endswith("\n") else l + "\n")
            with open(path, "w") as f:
                f.writelines(keep)
        todo = [it for it in items if it["id"] not in done]
        print(f"[{bench}] {len(items)} items, {len(done)} done, {len(todo)} to generate", flush=True)
        sp = SamplingParams(temperature=c["temperature"], top_p=c["top_p"], max_tokens=c["max_tokens"],
                            seed=SEED if c["temperature"] > 0 else None)
        for s in range(0, len(todo), CHUNK):
            chunk = todo[s:s + CHUNK]
            prompts = [build_prompt(tok, it[c["field"]] + c.get("suffix", "")) for it in chunk]
            t0 = time.time()
            outs = llm.generate(prompts, [sp] * len(prompts), use_tqdm=False)
            lines = []
            for it, p, o in zip(chunk, prompts, outs):
                g = o.outputs[0]
                think, final, status = split_think(g.text)
                lines.append(json.dumps({
                    "id": it["id"], "bench": bench, "prompt_sha256": hashlib.sha256(p.encode()).hexdigest(),
                    "generation": g.text, "think": think, "final": final, "status": status,
                    "finish_reason": g.finish_reason, "n_gen_tokens": len(g.token_ids),
                    "n_prompt_tokens": len(o.prompt_token_ids),
                    "gen_sha256": hashlib.sha256(g.text.encode()).hexdigest()}, ensure_ascii=False))
            with open(path, "a") as f:
                f.write("\n".join(lines) + "\n")
                f.flush(); os.fsync(f.fileno())
            print(f"[{bench}] +{len(chunk)} in {time.time()-t0:.0f}s", flush=True)
        # final integrity: exactly one record per id
        ids = [json.loads(l)["id"] for l in open(path)]
        assert len(ids) == len(set(ids)) == len(items), (bench, len(ids), len(set(ids)), len(items))
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(meta, open(os.path.join(a.out, "run_meta.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
