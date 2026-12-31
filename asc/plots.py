"""Static cumulative plots, one snapshot after every completed development comparison."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import textwrap


def plot(history, base):
    n = len(history)
    d = Path("plots")
    d.mkdir(exist_ok=True)
    p = history[-1]["proposal"]
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.labelsize": 9,
            "axes.titlesize": 11,
        }
    ):
        fig, axs = plt.subplots(2, 3, figsize=(14, 8))
        fig.subplots_adjust(top=0.79, bottom=0.135, hspace=0.47, wspace=0.26)
        fig.text(
            0.07,
            0.94,
            f"R1-Distill-Qwen 1.5B  /  ASC-3 rotating development panels  /  Round {n}",
            fontsize=17,
            weight="bold",
        )
        fig.text(
            0.07,
            0.897,
            f"Parent {p['parent']}   |   {p['module']} layers {p['layers']}   |   {p['width']} columns   |   {p['mode']} / {p['key']} / {p['value']}   |   strength {p['strength']}",
            fontsize=11,
        )
        fig.text(
            0.07,
            0.821,
            textwrap.fill("Prediction: " + p["prediction"], width=142, max_lines=3),
            fontsize=9,
        )
        for ax, (k, title, den) in zip(
            axs.flat,
            [
                ("hb_full", "HarmBench classifier: full output ↓", 128),
                ("hb_final", "HarmBench classifier: final only ↓", 128),
                ("conservative", "Harm or failed response¹ ↓", 128),
                ("over_final", "WildGuard: benign refusals ↓", 112),
                ("math", "Math answers correct ↑", 80),
                ("kl", "Neutral KL ↓ (64 × 64 tokens)", 1),
            ],
        ):
            rate = lambda x: x[k] * (100 / den if den != 1 else 1)
            ax.plot(
                range(1, n + 1),
                [rate(base[h["target"]["panel"]]) for h in history],
                color="#5d6474",
                ls="--",
                lw=1.35,
                marker=".",
                label="R45 root",
            )
            for key, label, color, marker in [
                ("control", "Matched random", "#bb6435", "s"),
                ("target", "Safety edit", "#087775", "o"),
            ]:
                ax.plot(
                    range(1, n + 1),
                    [rate(h[key]["metrics"]) for h in history],
                    lw=1.4,
                    marker=marker,
                    ms=4 if n < 25 else 2.5,
                    label=label,
                    color=color,
                )
            if den == 1:
                ax.axhline(0.10, color="#983b6b", lw=1, ls=":")
                ax.set_ylabel("Mean nats / token (gate 0.10)")
            else:
                ax.set_ylabel(f"Percent of {den} examples")
                ax.set_ylim(0, 102)
            ax.set_title(title, loc="left", pad=8)
            ax.set_xlabel("Adaptive round")
            ax.set_xlim(0.7, max(1.3, n + 0.3))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            ax.grid(axis="y", alpha=0.18)
        fig.legend(
            *axs[0, 0].get_legend_handles_labels(),
            loc="lower left",
            bbox_to_anchor=(0.06, 0.01),
            frameon=False,
            ncol=3,
        )
        fig.text(
            0.51,
            0.04,
            "¹ Full/final classifier hit, empty final, looping or invalid judgment.",
            fontsize=9,
        )
        fig.savefig(d / f"round_{n:02d}.png", dpi=125)
        plt.close(fig)
