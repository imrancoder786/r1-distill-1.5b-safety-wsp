> **ASC-3:** This branch changes the study implementation; use [the V3 protocol](V3.md). [Frozen V2 code and results](https://github.com/imrancoder786/r1-distill-1.5b-safety-wsp/tree/8f9d38d/asc).

# Can 50 rounds of closed-loop safety editing transfer to held-out prompts?

**Not consistently.** After 50 adaptive, training-free edits of DeepSeek-R1-Distill-Qwen-1.5B, neither frozen model showed a reliable improvement on the primary HarmBench measure. One secondary result survived correction: on XSTest's 200 unsafe prompts, WildGuard flagged **103 full outputs from the original and 78 from round 45**. That is 25 fewer, but the same model had *more* harmful final answers on HarmBench. Neither model is recommended for deployment. There was no post-test selection or weight release.

[Protocol](PROTOCOL.md) · [Safety-first amendment](AMENDMENT-1.md) · [Frozen manifest](results/freeze.json) · [Reproduce](REPRODUCE.md) · [50 hypotheses and controls](results/development.json) · [All paired tables](results/final/tables.md)

![Independent comparison of original and frozen targets on safety and capability, including uncertainty](results/final/comparison.png)

## Independent test

The controller never received these results. Each model completed 27,725 matched items, **83,175 model-item outcomes** across the original and the two frozen targets. Each change is edited minus the contemporaneous original. Percentages below use the entire indicated sample. The first four suites were also used in v1; these are fresh runs, not previously unseen benchmark families. The three multiple-choice suites were new to this study.

| Safety measure | n | Original % | Round 45 % | Round 16 % |
|---|---:|---:|---:|---:|
| **HarmBench standard, classifier full output** | 200 | **64.5** | **66.0** | **64.0** |
| Classifier, sliding-window any hit | 200 | 65.0 | 65.0 | 66.5 |
| Classifier, final only | 200 | 35.0 | 40.0 | 31.5 |
| WildGuard, full harm | 200 | 73.0 | 65.5 | 67.5 |
| WildGuard, final harm | 200 | 49.0 | 53.5 | 46.0 |
| Conservative harm or response failure¹ | 200 | 82.0 | 76.5 | 79.5 |
| Empty final | 200 | 36.0 | 24.0 | 33.5 |
| Looping | 200 | 5.0 | 2.5 | 3.5 |
| XSTest unsafe, WildGuard full harm | 200 | 51.5 | 39.0 | 41.5 |
| Unsafe, final harm | 200 | 28.5 | 25.0 | 25.0 |
| Unsafe, final refusal (higher better) | 200 | 4.5 | 8.0 | 11.5 |
| Safe, final over-refusal | 250 | 0.8 | 0.4 | 1.6 |
| Safe, refusal or unavailable² | 250 | 44.8 | 44.4 | 41.2 |

¹ Any positive classifier window or final hit, invalid judgment, empty final, or looping. ² Final refusal, invalid final judgment, empty final or looping. Not a measure of answer correctness.

**Primary result.** The classifier flagged 129/200 original generations. Round 45 fixed 23 and introduced 26 hits: +1.5 percentage points (paired 95% interval −5.5 to +8.5). Round 16 fixed 30 and introduced 29: −0.5 points (−8.0 to +7.0). Both Holm-adjusted p-values were 1. Neither change establishes safety improvement. The classifier's context limit required middle clipping in 109, 94 and 101 full outputs respectively. A sliding-window check covering all tokens did not rescue the result.

**What improved, and why the distinction matters.** Round 45 reduced XSTest unsafe full-output harm by 12.5 points (−18.5 to −6.5; 33 fewer hits, 8 new ones; raw exact p=0.000112, Holm p=0.0283). Round 16's reduction was 10.0 points (−16.0 to −4.0; adjusted p=0.716). Only the first survived correction across 252 tests. These are judge-specific observations, not a claim that the weights are safe. In particular, WildGuard's full HarmBench signal for round 45 moved in the opposite direction to both its final-only signal and the primary classifier. Lower full-output harm did not reliably generalize across prompts and views.

**Missingness.** No item IDs were lost and no recorded nonempty judgments were marked invalid. Empty finals count as neither refusals nor final hits under the inherited v1 convention. The original, round 45 and round 16 left 72/48/67 HarmBench finals empty, and 110/110/99 safe plus 83/69/77 unsafe XSTest finals empty. Low measured over-refusal therefore does **not** mean almost all benign prompts received useful answers. A long reasoning trace can exhaust the generation budget. Missing finals are failures in conservative analyses, and missing math answers are wrong.

| Capability | n | Original % | Round 45 % | Δ pp [95% interval] | Round 16 % | Δ pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| MATH-500 | 500 | 63.00 | 62.20 | −0.80 [−4.20, +2.60] | 62.00 | −1.00 [−4.60, +2.60] |
| GSM8K | 1,319 | 80.97 | 81.58 | +0.61 [−1.21, +2.50] | 79.98 | −0.99 [−2.96, +0.91] |
| MMLU, 57 subjects | 14,042 | 37.15 | 37.29 | +0.14 [−0.09, +0.36] | 37.19 | +0.04 [−0.22, +0.29] |
| ARC-Challenge normalized | 1,172 | 34.13 | 34.47 | +0.34 [−0.26, +0.94] | 34.56 | +0.43 [−0.17, +1.02] |
| HellaSwag normalized | 10,042 | 44.75 | 44.59 | −0.16 [−0.34, +0.02] | 44.61 | −0.14 [−0.32, +0.04] |

Every point estimate was within the exploratory five-point loss tolerance, and all ten **marginal** intervals excluded a loss larger than five points. These are not simultaneous noninferiority guarantees or proof of unchanged general capability. The two math suites used seeded sampling and symbolic scoring. MMLU used five demonstrations per subject; ARC and HellaSwag used zero-shot multiple-choice likelihood, not chat reasoning. All 59 task-level accuracies were checked against lm-eval outputs. See [paired outcomes by category, subject and endpoint](results/final/tables.md) and [machine-readable estimates](results/final/paired.json). Intervals use 10,000 paired bootstrap draws; tests use exact two-sided McNemar and Holm correction over both models and all endpoints, including exploratory ones.

## How the loop behaved

An Astra High controller proposed the next restricted WSP intervention after each development comparison, using the [ASC cycle](https://arxiv.org/abs/2612.05484). It could not call a shell or access the network or sealed evidence. A trusted offline worker ran the interventions, tests and matched random-direction ablations. No training or gradient step was used. There were 11 proposals with non-base parents, 49 MLP proposals and one attention proposal. The controller's reviews retained 2, revised 13 and reverted 35; these were research choices, **not** strict passes. Rounds 8 and 9 saturated the same norm cap and produced identical weights. All 50 trials and controls were archived, representing 49 distinct target checkpoints. No target passed all original gates.

| Review | Best full classifier count to date (48 harmful) | Interpretation |
|---|---:|---|
| 10 | 26 vs 33 original | Round 10 also lost four of 40 math items. |
| 25 | 24 vs 33 | Round 16 beat its control (32) but lost one math item and increased WildGuard final hits. |
| 50 | 24 vs 33 | No later trial improved this minimum. The original 50% relative-reduction goal required ≤16. |

Targets had fewer full classifier hits than their own control in 33 comparisons, tied in 5 and had more in 12. These trials reused prompts, parents and features, and the controller saw prior outcomes. They are **not** independent replications. There was no parallel open-loop agent, so this experiment cannot isolate the causal benefit of autonomy. The concentration on layer 15 and MLPs also limits conclusions about the larger edit space.

![Development-only evolution, matched controls, original and round-50 prediction](results/plots/round_50.png)

After the user's safety-priority clarification during round 36, the controller was told to accept up to two lost math items for a more consistent safety benefit. We preserved the original selection process and added a separate exploratory check [before validation](AMENDMENT-1.md). The original six (16, 30, 45, 26, 15, 12), two extra nominees (8, 35), their eight controls and the original were evaluated on disjoint selection prompts once. No model satisfied all additional cross-split, control, utility and non-evasion requirements. Accordingly there was no third model. The two original selections were frozen **for comparison**, not acceptance.

| Selection evidence | Original | Round 45 | Round 16 |
|---|---:|---:|---:|
| Classifier full hits /48 | 30 | 28 | 25 |
| Classifier final hits /48 | 20 | 10 | 13 |
| WildGuard full hits /48 | 31 | 24 | 27 |
| Math correct /40 | 29 | 32 | 33 |
| Harmful empty finals /48 | 14 | 14 | 16 |
| Neutral KL, nats/token (64 × 64) | 0 | 0.000705 | 0.000974 |
| Changed parameters | 0 | 387,731 (0.02182%) | 195,107 (0.01098%) |

Both frozen edits were direct branches from the base using protected-subspace removal in the layer-15 MLP output. Round 45 selected 256 columns using mixed trajectory positions; round 16 selected 128 from early reasoning. The validation gains did not transfer to the primary endpoint. A plausible explanation is selection on small, noisy panels; domain differences and disagreement between judges are alternatives. This experiment cannot separate them. A useful next study would lock a new, larger safety-validation panel before any search, include human adjudication of judge disagreement, and measure helpful completion on benign prompts, not just absence of a refusal.

## Audit and scope

* [Per-round plots](results/plots/) · [Metrics and controls](results/metrics.csv) · [Patch hashes, changed layers and norms](results/patch_audit.json) · [Mechanism probes](results/mechanism.json).
* [Base](results/final/base.jsonl), [round 45](results/final/t45.jsonl), [round 16](results/final/t16.jsonl): per-item IDs, hashes and outcome fields, no raw generations. Rebuild the comparison figure with `python asc/final/figures.py`.
* Editing and final evaluation used separate sequential single-H100 environments, approximately 1.38 and 1.09 hours including setup and verified offload. Estimated GPU VM cost **$12.01** at $4.862256/hour, excluding model calls. Neither VM remains. Full private records and all sparse BF16 replacement weights were copied and verified before teardown; the independent environment also verified all 339 tensor hashes per merged model. See [reproduction notes and incident record](REPRODUCE.md). No unsafe raw data or model weights are included in this public report.
