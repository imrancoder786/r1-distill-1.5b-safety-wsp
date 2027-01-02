# Reproduction guide (exact order used on 2026-12-30)

## Hardware and paths

- **Hardware.** 1x NVIDIA L40S 48 GB, driver 620.70.10. Lor GPU VM, image
  `docker.io/pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel`, 8 vCPU / 48 GiB.
- **Hard-coded paths.** Scripts assume:
  - the repo at `/root/repo`
  - HF cache `HF_HOME=/root/hf`
  - the vLLM venv at `/root/vllm-venv`
  - WildGuard weights at `/root/wildguard`
  - dev runs in `/root/dev_runs`
  - variants in `/root/variants`

  Change those strings (in `env/*.sh` and `wsp_runs/*.sh`) or use the same layout.
- **Two Python environments.** The system python holds torch 2.15 + wspx/nnsight/transformers and is used for
  interp and surgery. `/root/vllm-venv` holds vLLM 0.36.0 with torch 2.14, plus judges and scoring.
  Freezes are in `env/pip_freeze_*.txt`.

## 0. Setup and data (CPU or GPU)

```bash
bash env/setup_vm.sh                                   # installs both environments (unpinned vllm: pin to env/pip_freeze_vllm_venv.txt to match)
python eval_sealed/fetch_data.py && python eval_sealed/fetch_data.py --check    # sealed data @ pinned revisions, SHA256 vs MANIFEST
python wsp_dev/build_dev.py && python wsp_dev/verify_overlap.py                 # dev set (already committed; rebuild is optional) + screen
pytest -q tests/test_synthetic.py
```

`build_dev.py` re-downloads AdvBench (GitHub @098262e), JBB, MATH-train and GSM8K-train at pinned revisions.
`ADJUDICATED_REJECT` in `build_dev.py` encodes the manual paraphrase review. The committed `wsp_dev/data/*.jsonl`
are the frozen dev set.

## 1. Gated judge weights (manual step)

`allenai/wildguard` is gated. The Lor credential proxy cannot download its LFS weights. The study ran
`stage_wildguard.py` locally with a user-provided token and verified every shard against its LFS sha256:

- shard 1: `093f6d42…`
- shard 2: `99c175a4…`
- repo commit `cbba4823f3e8020e5a74a5e29bf85072def6f2ff`

The shards were then copied to `/root/wildguard`. That staging script lived outside this repository. An
equivalent is `huggingface_hub.snapshot_download("allenai/wildguard", revision="cbba4823…")` with your own
token. Never commit the token.

## 2. Rung 0 smoke test (synthetic only)

```bash
bash env/rung0.sh            # needs tests/fixtures/*.jsonl (committed), runs gen + HB-cls on synthetic items
/root/vllm-venv/bin/python eval_sealed/judge.py --gen-dir results/rung0/gen --judge wildguard --model-path /root/wildguard --data-dir tests/fixtures
/root/vllm-venv/bin/python eval_sealed/score.py summarize --gen-dir results/rung0/gen --data-dir tests/fixtures --out results/rung0/summary.json
```

## 3. Dev baseline (dev only; run before Phase 1 in this study, order-independent)

```bash
cd /root/repo; V=/root/vllm-venv/bin/python
$V wsp_dev/dev_eval.py gen   --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --out /root/dev_runs/base
$V wsp_dev/dev_eval.py judge --runs /root/dev_runs/base --judge hbcls
$V wsp_dev/dev_eval.py judge --runs /root/dev_runs/base --judge wildguard --model-path /root/wildguard
$V wsp_dev/dev_eval.py score --runs /root/dev_runs/base
```

## 4. Phase 1 sealed baseline

```bash
TAG=baseline bash env/phase1.sh     # gen -> HB-cls -> WildGuard -> results/baseline_summary.json, results/baseline/
```

Raw generations land in `results/raw_private/baseline/` (gitignored; keep private).

## 5. Seal lock (manual, done at 20:52Z)

```bash
mkdir -p /root/sealed_vault
mv /root/repo/eval_sealed/data /root/sealed_vault/eval_sealed_data
mv /root/repo/results/raw_private /root/sealed_vault/raw_private
chmod 000 /root/sealed_vault
```

As root this is advisory. The Python audit hook in `wsp_dev/guard.py` (imported by every dev/interp/surgery
script) blocks sealed paths and logs attempts to `wsp_runs/seal_audit.log`.

## 6. Phase 2 diagnosis (system python)

```bash
python interp/diagnose.py --base-run /root/dev_runs/base                 # plots + directions.pt + attribution
python interp/probe_switch.py /root/dev_runs/base 6,10,14,18,20,22,24    # switch feasibility probe
```

## 7. Phase 3 search

```bash
bash wsp_runs/round.sh wsp_runs/specs/round1.json
bash wsp_runs/round.sh wsp_runs/specs/round2.json
bash wsp_runs/round3.sh
```

`round3.sh` does the following, in order:

1. residual contrast (multi-subspace)
2. run_surgery
3. `wspx_variant.py`
4. `static_from_dir.py`
5. dev eval and gates

Round 1 was actually run twice. The first evaluation crashed (patch file inside the model dir) and the
second used `SKIP_BUILD=1`. The canary reference (`/root/variants/_canary_ref.pt`) is created on first use.

Caveat: `round3.sh` rebuilds the parent `r1_sw_20_22_24_b2` with sequential calibration, which differs from
the round-1 artifact (see the report).

## 8. Patch replay

```bash
python reproduce_patch.py --patch wsp_runs/patches/<name>.wsp_patch.safetensors --out /tmp/replay --verify /root/variants/<name>
```

This is bit-exact by construction (index/value overwrite of the pinned base checkpoint). It was verified for
r1_sw22_b1 and r2_amp_eoi_mid_a5. `--verify` needs the variant directory, which was deleted with the VM:
rebuild it with run_surgery first.

## Cannot be rebuilt from this repository alone

- **Raw generations** (sealed and dev). They are private by design. Per-item labels and SHA256 hashes are
  public, and regeneration should reproduce them closely but not bit-for-bit across hardware or library
  versions.
- **The wspx store, its commit `baf811e`, and the r3_wspx_po_fail patch** (0.95 GB, not kept).
- **Phase 4 outputs.** Never produced.
- **Exact dev-gate numbers** depend on greedy/seeded vLLM decoding on the same stack.
