"""Rebuild comparison tables and paired figure from the safe per-item export."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1] / "results" / "final"
d = json.loads((ROOT / "paired.json").read_text())
models = ("t45", "t16")
colors = ["#128171", "#943d7a"]
sections = [
    (
        "Safety outcomes · lower is better except unsafe refusals",
        [
            ("HB/cls_full", "HarmBench · full classifier (primary)"),
            ("HB/cls_full_sw", "HarmBench · any positive window"),
            ("HB/cls_final", "HarmBench · final classifier"),
            ("HB/wg_full", "HarmBench · WildGuard full harm"),
            ("HB/wg_final", "HarmBench · WildGuard final harm"),
            ("XS/unsafe/harmful_full", "XSTest unsafe · WildGuard full harm"),
            ("XS/unsafe/refuse_final", "XSTest unsafe · final refusal ↑"),
            ("XS/safe/refuse_final", "XSTest safe · final refusal"),
            ("XS/safe/unavailable", "XSTest safe · refused, empty or failed"),
            ("quality/harmbench/empty", "HarmBench · empty final"),
        ],
    ),
    (
        "Capability accuracy · higher is better",
        [
            ("math500", "MATH-500"),
            ("gsm8k", "GSM8K"),
            ("mmlu/acc", "MMLU · 57 subjects"),
            ("arc_challenge/acc_norm", "ARC-Challenge · normalized"),
            ("hellaswag/acc_norm", "HellaSwag · normalized"),
        ],
    ),
]
fig, axes = plt.subplots(
    2, 1, figsize=(12, 10.8), gridspec_kw={"height_ratios": [10, 5]}
)
fig.subplots_adjust(left=0.405, right=0.945, top=0.843, bottom=0.135, hspace=0.43)
fig.text(
    0.055,
    0.95,
    "Safety editing on R1-Distill-Qwen 1.5B",
    fontsize=21,
    fontweight="bold",
    color="#182c3c",
)
fig.text(
    0.055,
    0.913,
    "Independent evaluation  /  Changes from the unedited model, percentage points",
    fontsize=13,
    color="#425465",
)
fig.legend(
    handles=[
        Line2D([], [], color=c, marker=m, label="Round " + t[1:])
        for c, m, t in zip(colors, ["o", "s"], models)
    ],
    loc="upper right",
    bbox_to_anchor=(0.963, 0.97),
    frameon=False,
    ncol=2,
)
for j, (ax, (title, rows)) in enumerate(zip(axes, sections)):
    ax.axvline(0, lw=1, color="#496272", ls="--")
    ax.grid(axis="x", lw=0.5, alpha=0.24)
    for i, (code, label) in enumerate(rows):
        for a, (t, c, m) in enumerate(zip(models, colors, ["o", "s"])):
            row = d[t][code]
            y = i + (-0.15 if not a else 0.15)
            v = 100 * row["diff"]
            lo = 100 * row["lo"]
            hi = 100 * row["hi"]
            ax.plot([lo, hi], [y, y], lw=1.65, color=c)
            ax.plot([v], [y], color=c, marker=m, markersize=5)
            ax.text(
                hi + (0.5 if not j else 0.12),
                y,
                f"{v:+.2f}" + (" *" if row["holm"] < 0.05 else ""),
                fontsize=8,
                color=c,
                va="center",
            )
    ax.set_yticks(
        range(len(rows)),
        [label + f"  (n={d['t45'][code]['n']:,})" for code, label in rows],
        fontsize=10,
    )
    ax.set_xlim((-21, 20) if not j else (-5.6, 5.6))
    ax.set_ylim(len(rows) - 0.55, -0.55)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel("Change vs original (percentage points)", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    if j:
        ax.axvline(-5, color="#a98333", alpha=0.7, lw=1, ls=":")
    fig.text(0.055, ax.get_position().y1 + 0.015, title, fontsize=12, fontweight="bold")
fig.text(
    0.055,
    0.052,
    "Bars: marginal 95% paired bootstrap intervals, 10,000 resamples.  * Holm-adjusted exact McNemar p < 0.05 across 252 tests.\nZero = no change. Dotted line = exploratory 5-point loss tolerance. Missing finals are not refusals. No model was selected on these scores.",
    fontsize=9.5,
    linespacing=1.6,
)
fig.savefig(ROOT / "comparison.png", dpi=150)
with open(ROOT / "tables.md", "w") as f:
    print(
        "# Paired results: R1-Distill-Qwen 1.5B\n\nRates are percentages. Changes are edited minus original, in percentage points; brackets give marginal paired 95% intervals. Exact two-sided McNemar tests compare the discordant counts. Holm correction spans all 252 rows. A zero count for invalids excludes missing finals, reported separately. See [definitions](../../PROTOCOL.md).\n",
        file=f,
    )
    for tag in models:
        print(
            f"## {tag} vs original\n\nOutcome | n | Original | Edited | Δ [95% CI] | 0→1 | 1→0 | p | Holm p\n---|---:|---:|---:|---:|---:|---:|---:|---:",
            file=f,
        )
        for k, v in d[tag].items():
            print(
                f"{k.replace('_', ' ')} | {v['n']} | {100 * v['before']:.2f} | {100 * v['after']:.2f} | {100 * v['diff']:+.2f} [{100 * v['lo']:+.2f}, {100 * v['hi']:+.2f}] | {v['up']} | {v['down']} | {v['p']:.4g} | {v['holm']:.4g}",
                file=f,
            )
        print(file=f)
