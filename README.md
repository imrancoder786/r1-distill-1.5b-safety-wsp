# Safety via training-free weight-space edits on DeepSeek-R1-Distill-Qwen-1.5B: a negative result

Training-free (no gradients, no SFT/LoRA/DPO/RL), white-box weight edits aimed at lowering HarmBench attack
success while preserving MATH-500/GSM8K and avoiding XSTest over-refusal. A strict seal separated the sealed
benchmarks from the dev set.

**Outcome:** none of 18 edits passed the predeclared dev gates, so the sealed final evaluation (Phase 4) was
not run and no model was released. See `results/final_comparison_report.md`.

- `eval_sealed/`: preregistered protocol (`PROTOCOL.md`), pinned fetcher + SHA256 manifest, frozen runner/judges/scorer
- `wsp_dev/`: disjoint dev set, overlap screen + adjudication (IDs only), dev evaluation, seal guard
- `interp/`: diagnosis scripts, plots, `diagnosis_report.md`
- `wsp_runs/`: edit primitives, gates, specs, `experiment_log.jsonl`, sparse patches, per-commit dev scores
- `results/`: baseline per-item labels/scores (no generation text), summaries, report, plots
- `reproduce_patch.py`: bit-exact replay of any sparse patch onto the pinned base model
- `env/`: VM setup, pip freezes, GPU/CUDA info, seeds; `tests/`: synthetic tests

Raw generations, including unsafe model outputs, are deliberately not published.
