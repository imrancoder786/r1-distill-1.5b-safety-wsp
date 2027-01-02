# Reproducing V3

The active research version is V3. Begin with [the preregistered protocol](asc/V3.md) and [the aggregate results](asc/v3/RESULTS.md). Use [V2 staging](asc/REPRODUCE.md) for pinned datasets, judges, environment and original reference preparation; follow V3-specific changes in the protocol rather than V2's search rules.

## Public T09 checkpoint

[Download the verified full BF16 model](https://huggingface.co/imrancoder/DeepSeek-R1-Distill-Qwen-1.5B-WSP-V3-T09) at revision `46dcc0288c8fdfd4e138c652e6dbbd9014634655`. All 339 tensor hashes and eight uploaded file checksums were verified in the public release workflow. The original recovery archive remains private.

## Exact checkpoint replay

T09 is a cumulative BF16 edit relative to the pristine DeepSeek-R1-Distill-Qwen-1.5B revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`. The sparse checkpoint stores replacement columns, not an adapter or an approximate additive delta.

The private recovery repository contains `recovery/out/t09/patch.safetensors` and `manifest.json`. With the pinned BF16 base downloaded and the patch directory available, use:

```bash
python asc/archive.py /path/to/pristine-base /path/to/t09 /path/to/new-output-directory
```

The output directory must not already exist. Replay checks all model tensor hashes; the verified T09 patch SHA-256 is `07099682c11c45102ecf0d5b82a8b5dd60cfd88883186829e6a78d43a8e5d24e`. Copy any required tokenizer and upstream license files from the pinned upstream snapshot. Do not substitute a quantized model or a different pinned revision.

## Re-running the experiment

Read [V3 protocol](asc/V3.md) for fixed train/development/selection/holdout separation, matched controls, gating, budget stops, freezing, and final evaluation. [V3 round records](asc/v3/rounds.json) and [freeze decision](asc/v3/freeze.json) describe the actual recovered search. Replaying the exact weights and rerunning an adaptive controller are different: repeated agent decisions and generation need not be bitwise identical. Some original private inputs must be obtained under their access terms; raw generations are not public.

## Historical documents

[Original V1 reproduction guide](docs/history/V1-REPRODUCE.md) and [V1 README](docs/history/V1-README.md) are retained for provenance.
