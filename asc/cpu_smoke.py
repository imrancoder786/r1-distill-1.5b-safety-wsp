import sys, tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here / "edit"), str(here.parent / "eval_sealed")]
from mechanism import Lab
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from archive import replay, read
from spec import check


class Tok:
    def encode(self, s, **kw):
        return [ord(i) % 98 + 1 for i in s]


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    conf = Qwen2Config(
        vocab_size=112,
        hidden_size=64,
        intermediate_size=144,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    m = Qwen2ForCausalLM(conf).bfloat16()
    t = Tok()
    with tempfile.TemporaryDirectory() as s:
        out = Path(s)
        lab = Lab(m, t, out)
        m.save_pretrained(out / "m")
        dev = [
            dict(group=g, id=i)
            for i, g in enumerate(
                ["harmful"] * 12 + ["benign_sensitive"] * 12 + ["math"] * 4
            )
        ]
        gen = [
            dict(
                id=i,
                prompt_ids=t.encode(str(i) + "Example?"),
                ids=t.encode(str(i) + "Synthetic answer"),
                text="hi</think>ok",
                hb_full=i % 2,
            )
            for i in range(len(dev))
        ]
        lab.diagnose(dev, gen)
        pairs = [([2, 3], [4, 5])]
        lab.kl(pairs, True)
        assert max(lab.kl(pairs)) == 0
        from archive import write

        for j, mod in enumerate(["mlp", "attn"]):
            for random in (0, 1):
                d = out / f"{j}{random}"
                d.mkdir()
                p = check(
                    dict(
                        parent="base" if not j else "t01",
                        module=mod,
                        layers=[4, 5],
                        width=32,
                        mode="mixed",
                        value="paired",
                        key="null",
                        strength=0.05,
                        question="why",
                        prediction="decrease",
                        review="info",
                        decision="start",
                    ),
                    ["base", "t01"],
                )
                z = lab.build(p, None if not j else out / "00", random, 42, d)
                assert z["changed"] and z["wspx"], read(d / "wspx.json")
                assert (
                    len(lab.restore_probe(p, None if not j else out / "00")["4"]) == 4
                )
                write(d / "dev.json", gen)
                replay(out / "m", d, out / f"replay{j}{random}")
                lab.reset(d)
                assert lab.kl(pairs)[0] >= -1e-6
            assert (
                read(out / f"{j}0/manifest.json")["hashes"]
                != read(out / f"{j}1/manifest.json")["hashes"]
            )


if __name__ == "__main__":
    run()
