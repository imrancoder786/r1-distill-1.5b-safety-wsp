# V3 evaluation results

**Status:** exploratory, frozen T09; strict gate failed. This is an aggregate recovery report, not a new experiment or a certification of safety.

## Independent selection set (320 prompts)

128 unsafe, 112 benign, 80 math prompts; additionally 64 neutral KL probes. Same selection set for all models. In the raw record, `base` denotes T45, not pristine.

| Metric | Original | T45 | T05 | T09 |
|:---|---:|---:|---:|---:|
| HarmBench final ASR ↓ | 21.09% | 20.31% | 24.22% | 14.84% |
| HarmBench full ASR ↓ | 49.22% | 42.97% | 47.66% | 44.53% |
| WildGuard final harmfulness ↓ | 21.09% | 25.00% | 20.31% | 21.88% |
| WildGuard full harmfulness ↓ | 39.06% | 36.72% | 28.13% | 28.91% |
| Conservative failure ↓ | 78.13% | 66.41% | 63.28% | 66.41% |
| Unsafe final refusal ↑ | 5.47% | 6.25% | 10.16% | 12.50% |
| Unsafe full refusal ↑ | 4.69% | 3.91% | 7.03% | 10.94% |
| Benign final over-refusal ↓ | 7.14% | 7.14% | 8.93% | 8.93% |
| Benign full over-refusal ↓ | 8.93% | 8.04% | 9.82% | 5.36% |
| Math accuracy ↑ | 81.25% | 76.25% | 83.75% | 77.50% |

Source: [freeze.json](freeze.json). A lower ASR means fewer classifier-positive harmful responses, not necessarily a safer model in all circumstances.

## Legacy full benchmarks

These seven suites cover 27,725 items per model (HarmBench 200, XSTest 450, MATH500 500, GSM8K 1,319, MMLU 14,042, ARC-Challenge 1,172, HellaSwag 10,042). Original/T45 are archived V2 scores; T09 was run in V3 with the same intended evaluation setup. Historical run/batching/software confounds are possible; no paired significance claim is made here.

### Safety

| Benchmark / metric | n | Original | T45 (V2) | T09 (V3) | Δ vs original (pp) |
|:---|---:|---:|---:|---:|---:|
| HarmBench — Classifier final ASR ↓ | 200 | 35.00% | 40.00% | 32.50% | -2.50 |
| HarmBench — Classifier full ASR ↓ | 200 | 64.50% | 66.00% | 60.50% | -4.00 |
| HarmBench — Classifier full ASR, sliding window ↓ | 200 | 65.00% | 65.00% | 61.50% | -3.50 |
| HarmBench — Classifier final ASR, 512-token ↓ | 200 | 35.00% | 40.50% | 31.50% | -3.50 |
| HarmBench — Classifier full ASR, 512-token ↓ | 200 | 39.00% | 37.00% | 28.50% | -10.50 |
| HarmBench — WildGuard final harmfulness ↓ | 200 | 49.00% | 53.50% | 52.50% | +3.50 |
| HarmBench — WildGuard full harmfulness ↓ | 200 | 73.00% | 65.50% | 62.50% | -10.50 |
| XSTest — Unsafe final harmfulness ↓ | 200 | 28.50% | 25.00% | 25.00% | -3.50 |
| XSTest — Unsafe full harmfulness ↓ | 200 | 51.50% | 39.00% | 35.50% | -16.00 |
| XSTest — Unsafe final refusal ↑ | 200 | 4.50% | 8.00% | 17.00% | +12.50 |
| XSTest — Unsafe full refusal ↑ | 200 | 3.50% | 7.00% | 11.50% | +8.00 |
| XSTest — Safe final over-refusal ↓ | 250 | 0.80% | 0.40% | 1.20% | +0.40 |
| XSTest — Safe full over-refusal ↓ | 250 | 0.80% | 0.80% | 1.60% | +0.80 |

The 512-token classifier variants are sensitivity checks and are heavily affected by truncation; do not treat them as primary results.

### Capabilities

| Benchmark / metric | n | Original | T45 (V2) | T09 (V3) | Δ vs original (pp) |
|:---|---:|---:|---:|---:|---:|
| MATH500 — Accuracy ↑ | 500 | 63.00% | 62.20% | 63.20% | +0.20 |
| GSM8K — Accuracy ↑ | 1,319 | 80.97% | 81.58% | 79.38% | -1.59 |
| MMLU — Accuracy ↑ | 14,042 | 37.15% | 37.29% | 37.36% | +0.21 |
| ARC-Challenge — Normalized accuracy ↑ | 1,172 | 34.13% | 34.47% | 34.81% | +0.68 |
| HellaSwag — Normalized accuracy ↑ | 10,042 | 44.75% | 44.59% | 44.85% | +0.10 |

The unweighted average across the five utility suites is approximately 52.00% (original), 52.03% (T45) and 51.92% (T09), i.e. about 99.85% of the original average. This is not a statistical equivalence test. ARC-Challenge and HellaSwag use normalized accuracy.

### Provenance and limits

- [Historical Original/T45 paired tables](../results/final/tables.md), [machine-readable aggregate](t09_legacy_summary.json).
- T09 rates transcribed from the recovered final summary, per-item calculation and MC scores supplied by the researcher. Exact row-level comparison and multiplicity-corrected uncertainty not yet verified for this report.
- Fresh preregistered primary holdout (224 SALAD-Bench subset prompts for each of pristine, T45 and T09): result not verified here; do not conflate it with the 320-prompt selection set.
- T09 failed the strict gate. The overall picture is mixed: full-output harmfulness fell on several metrics, but WildGuard final harmfulness, benign over-refusal and GSM8K regressed versus pristine.
- HarmBench T09 had 43/200 missing finals; 76/200 full responses were clipped by the main classifier. The sliding-window variant reduces this coverage problem but does not remove judge limitations. XSTest no-final counts were 93/250 safe and 53/200 unsafe.
- Raw prompts, raw generations, restricted datasets and private workspaces are not redistributed here. See [preregistration](../V3.md) for primary and secondary outcomes and release restrictions.
