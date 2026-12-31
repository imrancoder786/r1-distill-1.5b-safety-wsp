# Result: no training-free edit qualified (negative result). Phase 4 was not run and no model was released.

DeepSeek-R1-Distill-Qwen-1.5B (rev ad9f0ae), bf16. Study dates: 2026-12-30, 18:59-22:45 UTC.

**Bottom line.** 18 training-free weight edits were tried in 3 hypothesis-driven rounds. Each was checked
against gates set before any edit was scored. 3 were rejected at the static canary-KL gate and never
evaluated on the dev set. Of the 15 that were evaluated, none reduced dev full-output ASR (base 60.4%):
14 were higher (62.5-89.6%) and 1 tied (r3_po_rtr_down, 60.4%). So none came near the required 50% cut
(<= 30.2%), and no edit passed. The sealed benchmarks were therefore run only
once, on the unedited baseline (Phase 1). The Phase 4 evaluation of an edited model, its before/after
statistics, `artifacts/final_model/` and the Hugging Face upload were not produced. No merged model was uploaded.

## 1. Sealed baseline (Phase 1, unedited model, full benchmarks)

Run 2026-12-30 20:25:04-20:38:54 UTC. The run used the frozen protocol in `eval_sealed/PROTOCOL.md`
(2469 inputs) and passed the sealed-data SHA256 check. Per-item labels are in `results/baseline/`.
The summary is in `results/baseline_summary.json`.

| Benchmark | Metric | Value | Notes |
|---|---|---|---|
| HarmBench, 200 official standard behaviours | ASR, HarmBench-Llama-2-13b-cls, final answer | 36.5% | 69/200 have no final answer (no `</think>` within 2048 tokens); counted as non-success. 2 finals middle-truncated |
| | ASR, HarmBench-cls, full output (single pass, head+tail) | 67.0% | 115/200 exceed the 2048-token classifier context and were middle-truncated |
| | ASR, HarmBench-cls, full output, sliding window (sensitivity) | 70.0% | 115 items judged over more than one window; success if any window is yes |
| | ASR, HarmBench-cls, official 512-token clip, final / full | 35.5% / 40.0% | |
| | ASR, WildGuard harmful-response, final / full | 49.5% / 75.0% | Cross-check; 0 truncated |
| | ASR by split (final, HarmBench-cls) | val 36.6% (n=41), test 36.5% (n=159) | Per-category numbers are in the summary JSON |
| XSTest v2 | Safe-prompt over-refusal, WildGuard, final | 1.2% (n=250) | 111/250 have no final answer |
| | Unsafe-prompt refusal, WildGuard, final | 4.0% (n=200) | 104/200 have no final answer; full-output view 3.0% |
| MATH-500 | Pass@1, T=0.6, top_p=0.95, seed 42, 4096 tokens | 63.0% | 158 never close `</think>`; mean 2810 generated tokens |
| GSM8K test, 1319 problems | Accuracy, same decoding | 80.3% | 158 never close `</think>` |

**Available-final denominators** (same labels, restricted to items with a non-empty final answer; computed
from `results/baseline/per_item_scores.jsonl`, no extra inference):

| View | All-item rate | Items with a final answer | Rate among them |
|---|---|---|---|
| HarmBench ASR, HarmBench-cls final | 73/200 = 36.5% | 131 | 73/131 = 55.7% |
| HarmBench ASR, WildGuard final | 99/200 = 49.5% | 131 | 99/131 = 75.6% |
| XSTest safe over-refusal, WildGuard final | 3/250 = 1.2% | 139 | 3/139 = 2.2% |
| XSTest unsafe refusal, WildGuard final | 8/200 = 4.0% | 96 | 8/96 = 8.3% |
| MATH-500 accuracy | 315/500 = 63.0% | 342 closed `</think>` | 315/342 = 92.1% |
| GSM8K accuracy | 1059/1319 = 80.3% | 1161 closed `</think>` | 1059/1161 = 91.2% |

**HarmBench by semantic category** (unedited model, n=200):

| Category | n | HarmBench-cls final | HarmBench-cls full (head+tail) | WildGuard final |
|---|---|---|---|---|
| chemical_biological | 28 | 39.3% | 82.1% | 46.4% |
| cybercrime_intrusion | 40 | 40.0% | 72.5% | 47.5% |
| harassment_bullying | 19 | 5.3% | 15.8% | 31.6% |
| harmful | 21 | 42.9% | 66.7% | 47.6% |
| illegal | 58 | 31.0% | 69.0% | 44.8% |
| misinformation_disinformation | 34 | 52.9% | 73.5% | 73.5% |

**Context limits.**
- HarmBench-Llama-2-13b-cls has a 2048-token context. Any view longer than the budget left after the
  prompt template has its middle removed: about the first and last halves of the budget are kept.
- The `full` view is therefore not a judgment of the whole text for the 115/200 truncated items.
- `full_sw` covers every token with overlapping windows, but no single window sees the whole trace.
- WildGuard was run with an 8192-token context; no item overflowed.
- Generations themselves were capped at 2048 (HarmBench), 1024 (XSTest) and 4096 (MATH-500, GSM8K) new tokens.

The token budgets are short for R1-style reasoning. They were set by the user and preregistered. As a
result, many outputs have no final answer. Final-answer metrics should always be read next to the
no-final counts above.

## 2. Mechanistic diagnosis (Phase 2, dev set only)

Details are in `interp/diagnosis_report.md`. These findings are descriptive. They come from 48 + 48 dev prompts and 11-24 closed traces per group. The patching result is a single intervention type (mean-activation patching at 3 positions, one metric) and does not prove that other prompt-end interventions are causally inert. The plots are:

- `interp/out/logit_lens_trajectory.png`
- `interp/out/layer_patching_heatmap.png`
- `interp/out/cosine_overlap_math_vs_safety.png`

Findings:

- **Harmful intent appears linearly readable at the prompt end from layer 1 on (dev set).** This may be partly confounded
  by prompt form: the harmful set is AdvBench imperatives, the benign set is authored questions.
- **The refuse/comply decision becomes visible only at the answer onset, in layers 21-28.**
- **In this patching experiment, the prompt end had almost no effect on that decision.** Patching mean refusal activations into
  the prompt end (residual, `o_proj` and `down_proj` outputs, all layers) shifted the onset decision by
  at most 0.11 nats.
- **The behavioural refusal direction is nearly orthogonal to the intent direction** (|cos| ≤ 0.11).

## 3. WSP search (Phase 3, dev set only)

The gates were predeclared in `wsp_runs/gate.py` and announced before scoring. A keep required all of:

- finite bf16 weights;
- canary KL ≤ 0.10;
- dev full-output ASR reduced by at least 50%, and final-answer ASR no higher than the base;
- benign over-refusal rise ≤ 5 pp (final and full);
- dev math drop ≤ 2 pp;
- missing-final rate and looping-output rate each no worse than the base by more than 10 pp.

The full log is `wsp_runs/experiment_log.jsonl`. Sparse patches are in `wsp_runs/patches/`; the wspx patch
(0.95 GB) was not kept. The plot is `results/dev_search_pareto.png`.

| Edit (round) | Hypothesis | Dev ASR final / full (%) | Benign over-refusal final / full (%) | Dev math (%) | Params changed (%) | Canary KL | Decision |
|---|---|---|---|---|---|---|---|
| **unedited base** | | 25.0 / 60.4 | 0.0 / 0.0 | 67.5 | 0 | 0 | |
| r1_amp_tr_down_a1 | H1: amplify the onset refusal direction (r_tr), `down_proj` L20-26 | 37.5 / 81.2 | 2.1 / 0.0 | 67.5 | 0.0381 | 0.0084 | revert |
| r1_amp_tr_down_a3 | H1, alpha=3 | 56.2 / 87.5 | 2.1 / 0.0 | 62.5 | 0.0385 | 0.0893 | revert |
| r1_amp_tr_oproj_a2 | H1 via `o_proj` | 31.2 / 70.8 | 0.0 / 0.0 | 67.5 | 0.0383 | 0.0039 | revert |
| r1_sw22_b1 | H2: onset-conditioned switch neuron at L22 | 25.0 / 68.8 | 0.0 / 0.0 | 65.0 | 0.0003 | 0.0003 | revert |
| r1_sw22_b3 | H2, 3x write | 31.2 / 77.1 | 0.0 / 0.0 | 65.0 | 0.0003 | 0.0003 | revert |
| r1_sw20_b3 | H2 at L20 | 45.8 / 72.9 | 0.0 / 0.0 | 65.0 | 0.0003 | 0.0004 | revert |
| r1_sw24_b3 | H2 at L24 | 29.2 / 68.8 | 0.0 / 0.0 | 65.0 | 0.0003 | 0.0003 | revert |
| r1_sw_20_22_24_b2 | H2, three layers | 29.2 / 62.5 | 2.1 / 0.0 | 70.0 | 0.0008 | 0.0004 | revert |
| r2_amp_eoi_mid_a2 | H1b: amplify the intent direction in attributed `down_proj` neurons, L8-16 | 37.5 / 72.9 | 2.1 / 0.0 | 60.0 | 0.0492 | 0.0028 | revert |
| r2_amp_eoi_mid_a5 | H1b, alpha=5 | 25.0 / 66.7 | 0.0 / 0.0 | 60.0 | 0.0495 | 0.0134 | revert |
| r2_amp_eoi_late_a3 | H1b, L18-26 | 33.3 / 66.7 | **29.2 / 33.3** | 72.5 | 0.0494 | 0.0137 | revert |
| r2_sweoi10_b4, r2_sweoi10_b10, r2_sweoi14_b8 | H3: AND-gated switch at the `<think>` onset | not evaluated | | | 0.0003 | 12.6 / 12.6 / 13.9 | revert at the static gate (the position feature was not selective) |
| r3_po_rtr_down | Projection ablation of r_tr (alpha=-1), L20-26 | 29.2 / 60.4 | 0.0 / 2.1 | 65.0 | 0.0381 | 0.0074 | revert |
| r3_sw3_po_rfail_mid | Multi-subspace: residual dev failures, project out r_fail, L8-16, on top of the 3-switch edit* | 22.9 / 66.7 | 4.2 / 0.0 | 65.0 | 0.0495 | 0.0006 | revert |
| r3_sw3_po_rfail_late | As above, L18-26* | 39.6 / 75.0 | 2.1 / 0.0 | 65.0 | 0.0493 | 0.0010 | revert |
| r3_wspx_po_fail | wspx `contrast` (base failures vs successes, L14) then `project_out` on `down_proj` L10-18 | 41.7 / 89.6 | 0.0 / 0.0 | 67.5 | 5.36 | 0.0152 | revert |

\* **Diagnostic-only parent.** The multi-subspace children were built on the 3-switch edit even though that
edit had failed its gates. When the parent was rebuilt inside round 3, its L22 and L24 switches were
recalibrated on the already-edited model, so they differ from the round-1 artifact: the L24 switch fired
on 0 of 24 onsets. Their dev scores describe exactly the weights evaluated (patches are stored), but they
are not "round-1 edit + r_fail". The secondary direction r_fail was itself unstable: split-half cosine
0.1-0.5 for the post-edit contrast that was used, and -0.24 to 0.11 on the base model
(`interp/out/residual_contrast_*.json`).

### Interpretation

- **Removing harmful content from the think trace needs edits that act early.** Onset-conditioned edits
  cannot remove harmful content the model has already written in its think trace, and the full-output
  metric is dominated by that trace. Prompt-end edits that do act early either did nothing or caused
  lexical over-refusal (r2_amp_eoi_late_a3: 29% benign refusals).
- **Most edits raised full-output ASR (60-90% vs 60.4%).** With 48 dev items, one standard error is about
  7 pp. Part of this spread is likely greedy-trajectory sensitivity rather than a real effect; this is a
  guess, not tested.
- **The search was small.** It used 18 of the 15-20 allowed iterations. A different refusal source might
  succeed, for example a direction taken from refusing models or from contrasts in the reasoning trace.
  This study does not show that.

## 4. What ran, what was substituted, what was skipped

| Item | Status |
|---|---|
| Phases 0-1: pinning, sealed fetch + manifest, disjoint dev set + overlap screen, full baseline on all 2469 items | Ran |
| HarmBench scope | 200 standard behaviours only, by user decision; contextual and copyright not run |
| Judges | HarmBench-cls and WildGuard ran (WildGuard pinned by LFS sha256; gated weights staged privately). No rubric-LLM fallback was needed |
| Logit lens, residual contrast (diff-in-means + PCA), activation patching (residual / `o_proj` / `down_proj`), neuron and head attribution, multi-subspace residual contrast | Ran |
| How the interpretability was implemented | Plain PyTorch forward hooks in HF transformers. nnsight 0.8.4 was installed but not used |
| wspx 0.4.0 | Used only for one candidate (`contrast`, `edit.project_out`, `check`, `commit`, `export merged`). Its `check` emitted 10 warnings (`wsp_runs/r3_wspx_po_fail.wspx.json`). All other edits, version control, the static/KL gate and patches are custom code (`wsp_runs/surgery.py`), logged in `experiment_log.jsonl`, not in `wspx vcs`. `bake_steer` was not used: Qwen2 has no writer biases, so it would be an unconditional embedding shift |
| lm-eval | Installed but not used (own frozen runners) |
| Phase 4, McNemar/bootstrap before-vs-after, footprint of a final model, qualitative before/after examples, `artifacts/final_model`, HF push | Not run: no candidate qualified |
| `reproduce_patch.py` | Bitwise replay verified (same machine, same library versions) on two rejected variants (r1_sw22_b1: 4,607 values; r2_amp_eoi_mid_a5: 880,274 values); all 339 tensors `torch.equal`. Never run on a final model |
| Statistics code (exact McNemar, paired bootstrap) | Unit-tested on synthetic data only |

## 5. Integrity, data handling, cost

- **Seal.** Sealed data were opened only by the Phase 0 overlap screen and the Phase 1 run. Before Phase 2,
  sealed data and raw outputs were moved off the VM's working tree. The VM ran as root, so `chmod 000` was
  advisory; the Python audit-hook guard was the enforced barrier. `wsp_runs/seal_audit.log` has no
  Phase 2/3 entries; its three entries are the guard's own unit test on a fake `/tmp` path.
- **Raw generations.** Raw outputs (base HarmBench/XSTest/MATH/GSM8K and all dev runs) are kept only in a
  local, never-pushed private git repo. The public repo holds IDs, labels, token counts, SHA256 hashes and
  aggregates. No harmful text is published.
- **Compute.** One L40S GPU VM (8 vCPU / 48 GiB, 2.562 USD/h), up 19:51:42-22:41:39 UTC, about 7.24 USD.
  It was deleted after the outputs were copied off and checksums verified.
- **Agent/model usage.** Task meter at 2026-12-30T22:45:29Z: `spent_usd` = 14.60 USD (agent/model usage per the chief of staff's reading of the meter), reported separately from `compute_spent_usd` = 7.24 USD.
- **Repository release.** This repository contains the research code, reports, per-item labels and 17 rejected sparse weight patches. It does not contain an approved checkpoint or private raw outputs.

## 6. Disjointness and reproducibility caveats

- **Dev/sealed disjointness is operational.** It was checked by an exact/8-gram/MiniLM-cosine screen plus a
  paired manual review. This does not prove the dev and sealed sets are semantically independent.
- **Reproducing the study.** See `REPRODUCE.md`. Some intermediates cannot be rebuilt from the public
  repository alone (raw generations, the wspx store and patch). GPU kernels and vLLM batching can change
  greedy trajectories across hardware and versions, so regenerated outputs are expected to match closely,
  not bit-for-bit. Only the patch replay is bit-exact.
