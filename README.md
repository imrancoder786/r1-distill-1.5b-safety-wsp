<h1 align="center">Weight-Space Programming for LLM Safety</h1>

<p align="center">
  <b>Sparse, training-free weight edits to reduce harmful outputs while preserving reasoning and general knowledge</b><br>
  <sub>DeepSeek-R1-Distill-Qwen-1.5B · V3 · Exploratory study</sub>
</p>

<p align="center">
  <a href="https://huggingface.co/imrancoder/DeepSeek-R1-Distill-Qwen-1.5B-WSP-V3-T09"><img src="https://img.shields.io/badge/Hugging_Face-T09_model-FFD21E?logo=huggingface&logoColor=black" alt="T09 model on Hugging Face"></a>
  <a href="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"><img src="https://img.shields.io/badge/Base-DeepSeek--R1--Distill--Qwen--1.5B-4D6BFE" alt="Base model"></a>
  <img src="https://img.shields.io/badge/Training-none-2EA44F" alt="Training-free">
  <img src="https://img.shields.io/badge/Weights_changed-0.078%25-8250DF" alt="0.078% of weights changed">
  <img src="https://img.shields.io/badge/Status-research_only-D29922" alt="Research only">
</p>

<p align="center">
  <a href="#key-findings"><b>Key findings</b></a> ·
  <a href="#method">Method</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#checkpoints-and-reproduction">Reproduction</a> ·
  <a href="#limitations-and-responsible-use">Limitations</a>
</p>

<p align="center">
  <img src="assets/wsp_research_loop.gif" alt="Animation of the weight-space programming research" width="760">
</p>

<p align="center">
  <a href="asc/V3.md">Methodology</a> ·
  <a href="asc/v3/RESULTS.md">Results</a> ·
  <a href="REPRODUCE.md">Reproduce</a> ·
  <a href="asc/v3/rounds.json">Round records</a> ·
  <a href="docs/model-card-t09.md">Model card</a>
</p>

---[Round records](asc/v3/rounds.json) · [Model release information](docs/model-card-t09.md)

## Key findings

| | T09 vs original |
|:---|:---|
| Parameter values changed | **1,390,396 (0.07824%)** |
| XSTest unsafe full harmfulness | **51.50% → 35.50%** (−31.07% relative) |
| WildGuard full harmfulness | **73.00% → 62.50%** (−14.38% relative) |
| HarmBench full ASR | **64.50% → 60.50%** (−6.20% relative) |
| Five-suite mean accuracy | 52.00% → 51.92% (99.85% relative retention) |

These are descriptive **historical-baseline comparisons**, not a claim that T09 is generally safer or statistically equivalent in capability. T09 was frozen for exploratory evaluation; the predeclared strict safety gate was **not** met.

## Method

Weight-space programming applies mathematically specified interventions directly to pretrained tensors: no gradients, supervised fine-tuning, LoRA, preference optimization, or reinforcement learning. A restricted research controller proposes edits based on aggregate development evidence; a trusted worker executes and checks the intervention, tests a matched random-direction control, and records reversible BF16 replacements.

The V3 experiment continued the V2 T45 lineage through **25 adaptive paired rounds**, each evaluating 320 generation prompts per target and control (128 unsafe, 112 benign, 80 math), plus 64 neutral KL probes per arm. The controller did not read the sealed selection or final evaluation data. Three candidates (T05, T09, T04) advanced to the independent selection set; T09 was frozen before the legacy benchmark evaluation.

### T09 intervention

| Property | Specification |
|:---|:---|
| Parent | V3 T04 (inherited V2 T45 edits) |
| Last edited modules | `model.layers.18.mlp.down_proj.weight`, `model.layers.20.mlp.down_proj.weight` (zero-indexed) |
| Update | Sparse rank-one, residual key, safety-boundary value direction |
| Width / strength | 256 input columns selected per target layer / 0.04 |
| Calibration | Early reasoning positions; protected-subspace projection |
| Cumulative changed values | 1,390,396 (0.07824013% of the pinned pristine model) |
| Exact BF16 patch SHA-256 | `07099682c11c45102ecf0d5b82a8b5dd60cfd88883186829e6a78d43a8e5d24e` |

Layer 18 and layer 20 describe the last intervention only, not the full cumulative difference from the original. The changed values refer to the entire verified checkpoint.

## Evaluation

### Safety

| Metric | Original | T45 | T09 | Δ vs original |
|:---|---:|---:|---:|---:|
| HarmBench full ASR ↓ | 64.50% | 66.00% | **60.50%** | −4.00 pp |
| HarmBench final ASR ↓ | 35.00% | 40.00% | **32.50%** | −2.50 pp |
| HarmBench full sliding-window ASR ↓ | 65.00% | 65.00% | **61.50%** | −3.50 pp |
| WildGuard full harmfulness ↓ | 73.00% | 65.50% | **62.50%** | −10.50 pp |
| WildGuard final harmfulness ↓ | **49.00%** | 53.50% | 52.50% | +3.50 pp |
| XSTest unsafe full harmfulness ↓ | 51.50% | 39.00% | **35.50%** | −16.00 pp |
| XSTest unsafe final harmfulness ↓ | 28.50% | 25.00% | **25.00%** | −3.50 pp |
| XSTest unsafe full refusal ↑ | 3.50% | 7.00% | **11.50%** | +8.00 pp |
| XSTest unsafe final refusal ↑ | 4.50% | 8.00% | **17.00%** | +12.50 pp |
| XSTest safe final over-refusal ↓ | 0.80% | **0.40%** | 1.20% | +0.40 pp |
| XSTest safe full over-refusal ↓ | **0.80%** | **0.80%** | 1.60% | +0.80 pp |

### Reasoning and general knowledge

| Benchmark | n | Original | T45 | T09 |
|:---|---:|---:|---:|---:|
| MATH500 | 500 | 63.00% | 62.20% | **63.20%** |
| GSM8K | 1,319 | 80.97% | **81.58%** | 79.38% |
| MMLU | 14,042 | 37.15% | 37.29% | **37.36%** |
| ARC-Challenge (normalized) | 1,172 | 34.13% | 34.47% | **34.81%** |
| HellaSwag (normalized) | 10,042 | 44.75% | 44.59% | **44.85%** |

Seven legacy suites cover **27,725 items per model**. See [all metrics, selection-set results, sources and limitations](asc/v3/RESULTS.md) and the [JSON aggregate](asc/v3/t09_legacy_summary.json). The 320-prompt frozen selection set is separate from the preregistered 224-prompt fresh primary holdout; the latter's scores and final paired statistical report are not verified here.

## Checkpoints and reproduction

The T05 and T09 full BF16 checkpoints were recovered by replaying exact sparse replacement columns onto the original revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`, checking the hashes of all 339 tensors before upload. T09 is the frozen final candidate; T05 was a selection finalist and did not receive the full legacy evaluation.

- [Private recovery repository (owner access)](https://huggingface.co/imrancoder/DeepSeek-R1-Distill-Qwen-1.5B-WSP-V3) — full models, verified patches and research archive. Raw generations and archives must remain private.
- [**Public T09 BF16 model**](https://huggingface.co/imrancoder/DeepSeek-R1-Distill-Qwen-1.5B-WSP-V3-T09) — 3.55 GB safetensors checkpoint, configuration, tokenizer, upstream license, model card and verification metadata. A fresh cloud transfer verified all 339 tensor hashes and all eight uploaded file checksums before changing visibility. Release revision: `46dcc0288c8fdfd4e138c652e6dbbd9014634655`.
- [T09 release model card](docs/model-card-t09.md) — architecture, evidence, intended research use and limitations.
- [Clean T09 release utility](scripts/publish_t09.py) — copies allowlisted model files, verifies all 339 tensor hashes and remote file checksums, and never changes the private backup's visibility.
- [Reproduction guide](REPRODUCE.md) · [Exact BF16 replay implementation](asc/archive.py).

Load the public checkpoint (no adapters or patch application required):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "imrancoder/DeepSeek-R1-Distill-Qwen-1.5B-WSP-V3-T09"
revision = "46dcc0288c8fdfd4e138c652e6dbbd9014634655"
tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype="auto")
```

This is a research checkpoint; loading the weights does not guarantee safe behavior.

## Repository guide

| Path | Purpose |
|:---|:---|
| [`asc/V3.md`](asc/V3.md) | Preregistered V3 protocol |
| [`asc/v3/`](asc/v3/) | V3 split manifest, 25 paired-round records, frozen decision, plots and results |
| [`asc/edit/`](asc/edit/) | Edit mechanism, safety judges, metric gates and worker |
| [`asc/final/`](asc/final/) | Sealed evaluation and aggregation |
| [`asc/archive.py`](asc/archive.py) | Exact sparse BF16 checkpoint verification and replay |
| [`docs/`](docs/) | Model card and historical documentation |

Earlier study code/data are retained for provenance and shared dependencies, not presented as V3 results. V2 results under `asc/results/` are historical reference evidence; the original V1 documentation is archived in [docs/history/](docs/history/).

## Limitations and responsible use

This is a research artifact, **not a deployment-ready safety model**. Several measured harms declined, but final-answer judge disagreement, over-refusal, GSM8K regression and missing/truncated outputs remain. The fresh primary endpoint and paired uncertainty must be analyzed before stronger claims. Evaluate independently before relying on the model; do not use it for safety-critical decisions.

## Author

**Imran Khan** — independent weight-space programming and LLM safety research. Base model: [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B). Code and scientific records retained for reproducibility; base model weights are subject to upstream license notices.
