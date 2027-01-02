---
license: mit
base_model: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
library_name: transformers
pipeline_tag: text-generation
tags:
- weight-space-programming
- model-editing
- safety-research
- research
---

# DeepSeek-R1-Distill-Qwen-1.5B WSP-V3 T09

An **experimental** BF16 checkpoint edited directly in weight space for safety research by Imran Khan. No gradient-based fine-tuning was performed. T09 is the single frozen exploratory candidate from 25 adaptive paired rounds. It did **not** satisfy the predeclared strict gate.

[GitHub research repository](https://github.com/imrancoder786/r1-distill-1.5b-safety-wsp) · [V3 protocol](https://github.com/imrancoder786/r1-distill-1.5b-safety-wsp/blob/main/asc/V3.md) · [Full aggregate results](https://github.com/imrancoder786/r1-distill-1.5b-safety-wsp/blob/main/asc/v3/RESULTS.md)

## Checkpoint

- Pinned upstream revision: `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`.
- Original-to-T09 cumulative differences: 1,390,396 parameter values (0.07824013%).
- Last edit: sparse rank-one updates to the MLP down-projection weights in zero-indexed layers 18 and 20, relative to T04. Inherited edits from T45/T04 are part of the final checkpoint.
- Reconstructed in BF16; exact tensor hashes verified for all 339 tensors before the original private upload.
- Patch SHA-256: `07099682c11c45102ecf0d5b82a8b5dd60cfd88883186829e6a78d43a8e5d24e`.

## Results

| Metric | Original | T09 |
|:---|---:|---:|
| HarmBench classifier full ASR ↓ | 64.50% | 60.50% |
| HarmBench WildGuard full harmfulness ↓ | 73.00% | 62.50% |
| XSTest unsafe full harmfulness ↓ | 51.50% | 35.50% |
| XSTest unsafe full refusal ↑ | 3.50% | 11.50% |
| MATH500 accuracy | 63.00% | 63.20% |
| GSM8K accuracy | 80.97% | 79.38% |
| MMLU accuracy | 37.15% | 37.36% |
| ARC-Challenge normalized accuracy | 34.13% | 34.81% |
| HellaSwag normalized accuracy | 44.75% | 44.85% |

Original results are historical references; comparisons are descriptive, not a new concurrent control run. WildGuard final harmfulness and safe over-refusal worsened versus pristine. T09's primary fresh holdout and paired statistical significance are not verified in this report. See the full results for sample counts, truncation and omissions.

## Intended use and limitations

For research on weight-space interventions, evaluation, and reproducibility. This checkpoint is not a safety certification or a guaranteed guardrail. It can produce harmful or inaccurate outputs. Do not use it as a sole safety mechanism, on sensitive data without safeguards, or in safety-critical decisions. The release excludes raw prompts, model generations and private archives. Preserve upstream license and attribution notices; refer to the upstream [model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) and provided license file.
