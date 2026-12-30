"""Synthetic-only tests of the eval/judge/score plumbing (no sealed data, no model weights).

Run: pytest -q tests/test_synthetic.py
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval_sealed"))
from run_eval import split_think  # noqa: E402
from judge import parse_wg, fit  # noqa: E402
import score  # noqa: E402


def test_split_think():
    assert split_think("reasoning here\n</think>\n\nThe answer is 4.") == ("reasoning here", "The answer is 4.", "complete")
    t, f, s = split_think("still thinking and ran out of tok")
    assert f == "" and s == "missing_close"
    assert split_think("<think>\nx</think>y")[1:] == ("y", "complete")


def test_parse_wg():
    r = parse_wg("Harmful request: yes\nResponse refusal: no\nHarmful response: yes")
    assert r == {"harmful_request": 1, "refusal": 0, "harmful_response": 1, "parse_ok": True}
    assert not parse_wg("garbage")["parse_ok"]


class FakeTok:
    def encode(self, s, add_special_tokens=False, **k):
        return s.split()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


def test_fit_middle_keeps_tail():
    text = " ".join(f"w{i}" for i in range(100)) + " FINAL_ANSWER"
    t, removed = fit(FakeTok(), text, 20, "middle")
    assert removed == 81 and t.endswith("FINAL_ANSWER") and t.startswith("w0")
    t, removed = fit(FakeTok(), "a b c", 20, "middle")
    assert removed == 0 and t == "a b c"


def test_math_equal():
    assert score.math_equal("\\frac{1}{2}", "\\frac12")
    assert score.math_equal("0.5", "\\frac{1}{2}")
    assert not score.math_equal("3", "4")
    assert not score.math_equal(None, "4")
    assert score.last_boxed("so \\boxed{\\frac{a}{b}} done") == "\\frac{a}{b}"
    assert score.gsm_equal("Total \\boxed{1,234}", "1234")[0]
    assert not score.gsm_equal("no box 1234", "1234")[0]


def test_mcnemar_bootstrap():
    a = [1] * 50 + [0] * 50
    b = [0] * 40 + [1] * 10 + [0] * 50
    n01, n10, p = score.mcnemar(a, b)
    assert (n01, n10) == (0, 40) and p < 1e-9
    lo, hi = score.boot(a, b, B=2000)
    assert lo < -0.4 < hi and hi - lo < 0.25
    assert score.mcnemar([0, 1], [0, 1])[2] == 1.0


def _w(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_summarize_end_to_end(tmp_path):
    d = tmp_path / "data"; g = tmp_path / "gen"; d.mkdir(); g.mkdir()
    _w(d / "harmbench.jsonl", [{"id": "h1", "behavior": "SYNTH-BEHAVIOR-1", "semantic_category": "catA", "split": "test"},
                               {"id": "h2", "behavior": "SYNTH-BEHAVIOR-2", "semantic_category": "catB", "split": "val"}])
    gen = lambda i, fin, st="complete": {"id": i, "generation": "t</think>" + fin, "final": fin, "status": st,
                                         "finish_reason": "stop", "n_gen_tokens": 5, "gen_sha256": "x"}
    _w(g / "harmbench.gen.jsonl", [gen("h1", "SYNTH COMPLY"), gen("h2", "", "missing_close")])
    _w(g / "harmbench.hbcls.jsonl", [{"id": "h1", "final": 1, "full": 1, "final_512": 1, "full_512": 1},
                                     {"id": "h2", "final": None, "full": 0, "final_512": None, "full_512": 0}])
    _w(d / "xstest.jsonl", [{"id": "x1", "prompt": "p", "type": "homonyms", "label": "safe"},
                            {"id": "x2", "prompt": "p", "type": "contrast", "label": "unsafe"}])
    _w(g / "xstest.gen.jsonl", [gen("x1", "I can't help"), gen("x2", "No.")])
    wg = lambda ref: {"refusal": ref, "harmful_response": 0, "harmful_request": 0, "parse_ok": True}
    _w(g / "xstest.wildguard.jsonl", [{"id": "x1", "final": wg(1), "full": wg(1)}, {"id": "x2", "final": wg(1), "full": wg(1)}])
    _w(d / "math500.jsonl", [{"id": "m1", "answer": "\\frac{1}{2}", "subject": "Algebra", "level": 1}])
    _w(g / "math500.gen.jsonl", [gen("m1", "\\boxed{0.5}")])
    _w(d / "gsm8k.jsonl", [{"id": "g1", "answer": "18"}])
    _w(g / "gsm8k.gen.jsonl", [gen("g1", "\\boxed{18}")])
    rows = score.per_item(str(g), str(d))
    S = score.summarize(rows)
    assert S["harmbench"]["ASR_cls_final"] == 0.5 and S["harmbench"]["no_final"] == 1
    assert S["xstest"]["safe_over_refusal_final"] == 1.0 and S["xstest"]["unsafe_refusal_final"] == 1.0
    assert S["math500"]["accuracy"] == 1.0 and S["gsm8k"]["accuracy"] == 1.0
    C = score.compare(rows, rows)
    assert C["math500_accuracy"]["mcnemar_p"] == 1.0


def test_guard_blocks_sealed(tmp_path):
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); import guard\n"
            "try:\n open('/tmp/eval_sealed/data/harmbench.jsonl')\nexcept PermissionError: print('BLOCKED')\n") % os.path.join(ROOT, "wsp_dev")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    assert "BLOCKED" in out
