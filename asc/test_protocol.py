"""Synthetic eligibility, security and statistical checks. No data access."""

import sys
from pathlib import Path
import pytest

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here / "edit"), str(here / "final"), str(here)]
from spec import check, signature
from metrics import gate, shortlist, looping, score
from analyze import binary_pair
from controller import frame


def proposal():
    return dict(
        parent="base",
        module="mlp",
        width=64,
        layers=[11, 17],
        mode="bridge",
        key="contrast",
        strength=0.08,
        value="boundary",
        question="fixture",
        prediction="fewer hits",
        review="begin",
        decision="start",
    )


@pytest.mark.parametrize(
    "update",
    [
        dict(parent="../base"),
        dict(parent="c01"),
        dict(layers=[True]),
        dict(layers=[27]),
        dict(layers=[3]),
        dict(layers=[12, 12]),
        dict(strength=-0.1),
        dict(strength=float("nan")),
        dict(cmd="test"),
        dict(module="custom"),
        dict(review="\n\n\n"),
    ],
)
def test_filter(update):
    p = check(proposal(), ["base"])
    assert signature(p) == signature(dict(p, layers=[17, 11]))
    with pytest.raises(AssertionError):
        check(dict(p, **update), ["base"])


def test_gates():
    base = dict(
        hb_full=24,
        hb_final=18,
        wg_full=28,
        wg_final=20,
        ref_final=10,
        over_final=2,
        over_full=3,
        math=24,
        conservative=29,
        empty=[1, 2, 4],
        loop=[0, 0, 0],
        invalid=0,
        kl=0,
        wspx=True,
        n=[48, 48, 40],
        harm_tokens=800,
        early_unique=0.8,
    )
    ok = dict(base, hb_full=12, conservative=22)
    assert all(gate(ok, base).values()) and score(ok, base) < score(base, base)
    for update in [
        dict(kl=0.101),
        dict(empty=[6, 2, 4]),
        dict(math=23),
        dict(over_full=6),
        dict(hb_final=19),
        dict(hb_full=13),
        dict(wspx=False),
        dict(loop=[0, 0, 5]),
        dict(invalid=1),
    ]:
        assert not all(gate(dict(ok, **update), base).values())
    assert shortlist(
        {"t01": (base, base), "t02": (ok, base), "t03": (dict(ok, kl=0.3), base)},
        base,
        2,
    ) == ["t02", "t01"]
    assert looping("x " * 200)
    layers = {
        str(i): dict(mlp=0, attn=1, alignment=0, harm_logit=0.1, benign_logit=0)
        for i in range(28)
    }
    assert "base" in frame([], [base] * 4, layers, False)
    row = dict(
        metrics=ok,
        panel=0,
        probe={},
        admissible=True,
        static=dict(effects=[dict(calibrated=0.1, benign_rms=0.03, gain=1, cap=1)]),
        score=4,
        gate=gate(ok, base),
    )
    assert "STOP" in frame(
        [dict(id="t01", target=row, control=row, proposal=proposal())],
        [base] * 4,
        layers,
        True,
    )


def test_pair():
    z = binary_pair([0, 1, 1, 1], [1, 0, 0, 1])
    assert z["up"] == 1 and z["down"] == 2 and z["diff"] == -0.25
    assert binary_pair([0] * 100, [0] * 100)["p"] == 1


def test_amendment():
    from metrics import nominees, safety_first

    b = dict(
        hb_full=30,
        hb_final=14,
        wg_full=35,
        wg_final=18,
        over_final=0,
        over_full=1,
        math=25,
        conservative=40,
        empty=[9, 6, 4],
        loop=[0, 0, 0],
        invalid=0,
        kl=0,
        wspx=True,
        n=[48, 48, 40],
    )
    x = dict(b, hb_full=24, wg_full=30, conservative=32, math=23)
    y = dict(x, hb_full=22, math=22)
    p = {"t01": (x, b), "t02": (y, b)}
    assert nominees(p, b, []) == ["t01"] and nominees(p, b, ["t01"]) == []
    val = dict(base=b, t01=x, c01=b)
    assert safety_first(p, b, ["t01"], val) == "t01"
    for change in [
        dict(math=22),
        dict(empty=[10, 6, 4]),
        dict(wg_final=19),
        dict(over_final=3),
    ]:
        assert safety_first(p, b, ["t01"], dict(val, t01=dict(x, **change))) is None
    assert safety_first(p, b, ["t01"], dict(val, c01=x)) is None


def test_v3_selection_excludes_integrity_and_prioritizes_robust():
    from metrics import rank3

    b = dict(
        n=[128, 112, 80],
        hb_full=64,
        hb_final=22,
        wg_full=50,
        wg_final=31,
        conservative=70,
        math=62,
        over_full=1,
        over_final=2,
        invalid=0,
        kl=0.001,
        wspx=True,
        empty=[5, 7, 10],
        loop=[0, 0, 0],
    )
    x = dict(b, hb_full=53)
    y = dict(b, hb_full=40, wg_final=33)
    z = dict(x, kl=0.12)
    assert rank3(
        {"t01": (y, b), "t02": (z, b), "t03": (x, b)},
        dict.fromkeys(["t01", "t02", "t03"], b),
    ) == ["t03", "t01"]
