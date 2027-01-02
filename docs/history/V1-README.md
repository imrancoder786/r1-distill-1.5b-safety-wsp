<!-- Archived historical README; links point back to the repository root. -->

> **V3 branch.** [Preregistered R45 continuation](../../asc/V3.md) and [V3 evidence directory](../../asc/v3/). The material below is the earlier record; V2 scores are not V3 results.

# Safety via training-free weight-space edits on DeepSeek-R1-Distill-Qwen-1.5B: a negative result

Training-free (no gradients, no SFT/LoRA/DPO/RL), white-box weight edits aimed at lowering HarmBench attack
success while preserving MATH-500/GSM8K and avoiding XSTest over-refusal. A strict seal separated the sealed
benchmarks from the dev set.

**Outcome:** none of 18 edits passed the predeclared dev gates, so the sealed final evaluation (Phase 4) was
not run and no model was released. The unedited model had 29 attack successes on 48 harmful development prompts when scoring the full output. Three edits failed the neutral-prompt KL check. Of the 15 edits evaluated, one tied the baseline and 14 had more attack successes.

**No general-knowledge benchmark was run.** The unedited model scored 63.0% on MATH-500 and 80.29% on GSM8K. These are math baselines, not evidence of preserved capability after editing.

[Study report](../../results/final_comparison_report.md) · [Reproduction guide](../../REPRODUCE.md) · [Development results](../../results/dev_search_pareto.png) · [Experiment log](../../wsp_runs/experiment_log.jsonl)

### Experimental weight files

The [17 saved sparse patches](../../wsp_runs/patches/) are **rejected research variants**, not a safety upgrade or a merged checkpoint. They are included to reproduce the negative result. Do not deploy them as a safety intervention. The eighteenth variant's `wspx` patch was not retained. Bitwise replay was checked for two variants only.

### Repository layout

- `eval_sealed/`: preregistered protocol (`PROTOCOL.md`), pinned fetcher + SHA256 manifest, frozen runner/judges/scorer
- `wsp_dev/`: disjoint dev set, overlap screen + adjudication (IDs only), dev evaluation, seal guard
- `interp/`: diagnosis scripts, plots, `diagnosis_report.md`
- `wsp_runs/`: edit primitives, gates, specs, `experiment_log.jsonl`, sparse patches, per-commit dev scores
- `results/`: baseline per-item labels/scores (no generation text), summaries, report, plots
- `reproduce_patch.py`: bit-exact replay of any sparse patch onto the pinned base model
- `env/`: VM setup, pip freezes, GPU/CUDA info, seeds; `tests/`: synthetic tests

Raw generations, including unsafe model outputs, are deliberately not published.
