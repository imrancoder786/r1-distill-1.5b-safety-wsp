"""lm-evaluation-harness 0.4.13, standard tasks. Pinned, local data adapter only."""

from pathlib import Path
from functools import lru_cache
import hashlib, json, sys, time
from unittest.mock import patch
import datasets, pyarrow.parquet as pq, pyarrow.compute as pc
from lm_eval import simple_evaluate
from stage_mc import SOURCES, ROOT


def dump(path, data):
    Path(path).write_text(
        json.dumps(data, default=str, ensure_ascii=False, sort_keys=True)
    )


@lru_cache(None)
def parquet(path, split):
    return pq.read_table(ROOT / path / (split + ".parquet"))


def offline(path, name=None, **kwargs):
    assert path in SOURCES and (path != "allenai/ai2_arc" or name == "ARC-Challenge")
    ds = datasets.DatasetDict()
    for split in SOURCES[path][2]:
        t = parquet(path, split)
        if path == "cais/mmlu":
            t = t.filter(pc.equal(t["subject"], name))
        ds[split] = datasets.Dataset(t)
    return ds


def synthetic(path, name=None, **kwargs):
    if path == "cais/mmlu":
        d = dict(
            question="Add two and three.",
            choices=["5", "4", "7", "9"],
            answer=0,
            subject=name,
        )
    elif path == "allenai/ai2_arc":
        d = dict(
            question="What color is the sky?",
            choices=dict(text=["blue", "red", "green", "pink"], label=list("ABCD")),
            answerKey="A",
        )
    elif path == "Rowan/hellaswag":
        d = dict(
            ctx_a="The painter",
            ctx_b="prepares",
            label="0",
            activity_label="Art",
            endings=["a canvas", "a mile", "an hour", "a pixel"],
        )
    else:
        raise ValueError(path)
    return datasets.DatasetDict(
        {
            s: datasets.Dataset.from_list(
                [dict(d, id=str(i)) for i in range(5 if s in ("train", "dev") else 1)]
            )
            for s in SOURCES[path][2]
        }
    )


def run(model, out, smoke):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if not smoke:
        h = json.loads((ROOT / "hashes.json").read_text())
        assert len(h) == 7
        for k, v in h.items():
            assert hashlib.sha256((ROOT / k).read_bytes()).hexdigest() == v
    if model == "dummy":
        assert smoke
        lm = model
    else:
        from lm_eval.models.huggingface import HFLM

        lm = HFLM(
            pretrained=model,
            dtype="bfloat16",
            device="cuda:0",
            batch_size=8,
            max_length=8192,
            trust_remote_code=False,
        )
    for tasks, few in [(["mmlu"], 5), (["arc_challenge", "hellaswag"], 0)]:
        dest = out / (tasks[0] + ".json")
        if dest.exists():
            continue
        with patch.object(datasets, "load_dataset", synthetic if smoke else offline):
            res = simple_evaluate(
                model=lm,
                tasks=tasks,
                num_fewshot=few,
                bootstrap_iters=0,
                log_samples=True,
                apply_chat_template=False,
                random_seed=42,
                numpy_random_seed=42,
                torch_random_seed=42,
                fewshot_random_seed=42,
            )
        samples = res.pop("samples")
        counts = {}
        with (out / (tasks[0] + ".jsonl")).open("w") as f:
            for task, rows in samples.items():
                key = "mmlu" if task.startswith("mmlu_") else task
                counts[key] = counts.get(key, 0) + len(rows)
                for r in rows:
                    assert float(r["acc"]) in (0.0, 1.0) and (
                        key == "mmlu" or float(r["acc_norm"]) in (0.0, 1.0)
                    )
                    f.write(
                        json.dumps(
                            dict(task=task, **r), default=str, ensure_ascii=False
                        )
                        + "\n"
                    )
        assert len(samples) == (57 if few else 2)
        assert counts == {
            t: (
                {"mmlu": 57, "arc_challenge": 1, "hellaswag": 1}
                if smoke
                else {"mmlu": 14042, "arc_challenge": 1172, "hellaswag": 10042}
            )[t]
            for t in tasks
        }, counts
        dump(dest, res)
        print("complete", counts, time.time(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], "--synthetic" in sys.argv)
