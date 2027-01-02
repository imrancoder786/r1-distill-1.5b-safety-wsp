#!/usr/bin/env python3
"""Build a clean, independently hash-checked public T09 model release.

Run in a CPU cloud notebook with internet and a Hugging Face read/write token
in HF_TOKEN (or a prior HF login). Only allowlisted T09 model files are copied.
The private backup never changes visibility. A new destination is created
private, uploaded, verified file-by-file, then made public only with --publish.
"""
import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
import torch

SRC = "imrancoder/DeepSeek-R1-Distill-Qwen-1.5B-WSP-V3"
DEST = "imrancoder/DeepSeek-R1-Distill-Qwen-1.5B-WSP-V3-T09"
BASE = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
REV = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
PATCH = "07099682c11c45102ecf0d5b82a8b5dd60cfd88883186829e6a78d43a8e5d24e"
ALLOWED = {"config.json", "generation_config.json", "tokenizer.json",
           "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
           "vocab.json", "merges.txt", "tokenizer.model", "chat_template.jinja",
           "model.safetensors.index.json", "LICENSE", "LICENSE.txt", "NOTICE",
           "NOTICE.txt", "LICENSE-MODEL", "LICENSE-CODE"}
CARD = Path(__file__).resolve().parents[1] / "docs/model-card-t09.md"

def is_weight(name):
    return re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name) is not None

def hash_file(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_tensors(folder, manifest):
    seen = set()
    for p in sorted(folder.glob("*.safetensors")):
        if not is_weight(p.name):
            raise RuntimeError(f"Unexpected weight file: {p.name}")
        with safe_open(p, framework="pt", device="cpu") as f:
            for name in f.keys():
                if name in seen:
                    raise RuntimeError(f"Duplicate tensor: {name}")
                tensor = f.get_tensor(name)
                digest = hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()
                if manifest["hashes"].get(name) != digest:
                    raise RuntimeError(f"Tensor hash mismatch: {name}")
                seen.add(name)
                del tensor
    if seen != set(manifest["hashes"]) or len(seen) != 339:
        raise RuntimeError("Missing or extra tensors")
    print(f"Verified {len(seen)} exact tensor hashes.", flush=True)

def remote_verify(api, folder, revision):
    entries = {x.path: x for x in api.list_repo_tree(DEST, recursive=True, revision=revision)
               if hasattr(x, "blob_id")}
    expected = {x.name for x in folder.iterdir() if x.is_file()}
    if set(entries) - expected - {".gitattributes"} or expected - set(entries):
        raise RuntimeError("Unexpected or missing files in release repo")
    for name in expected:
        p, entry = folder / name, entries[name]
        if p.stat().st_size != entry.size:
            raise RuntimeError(f"Size mismatch: {name}")
        if entry.lfs:
            sha = entry.lfs.sha256 if hasattr(entry.lfs, "sha256") else entry.lfs["sha256"]
            if hash_file(p) != sha:
                raise RuntimeError(f"Remote LFS hash mismatch: {name}")
        else:
            h = hashlib.sha1()
            h.update(f"blob {p.stat().st_size}\0".encode())
            with p.open("rb") as f:
                for c in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    h.update(c)
            if h.hexdigest() != entry.blob_id:
                raise RuntimeError(f"Remote Git blob mismatch: {name}")
    print(f"Verified {len(expected)} remote files at {revision}.", flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true", help="Make the verified clean repo public")
    args = parser.parse_args()
    api = HfApi()
    source_info = api.model_info(SRC)
    if not source_info.private:
        raise RuntimeError("The recovery repository must remain private.")
    source_rev = source_info.sha
    source_names = api.list_repo_files(SRC, revision=source_rev)
    names = sorted({p.split("/", 1)[1] for p in source_names if p.startswith("round-09/")
                    and "/" not in p.split("/", 1)[1]
                    and (p.split("/", 1)[1] in ALLOWED or is_weight(p.split("/", 1)[1]))})
    if not any(is_weight(n) for n in names) or "config.json" not in names or "tokenizer_config.json" not in names:
        raise RuntimeError("Required T09 model files missing from source.")
    manifest_path = hf_hub_download(SRC, "recovery/out/t09/manifest.json", revision=source_rev)
    manifest = json.loads(Path(manifest_path).read_text())
    if (manifest["revision"] != REV or manifest["sha256"] != PATCH
            or manifest["changed"] != 1390396 or not manifest["replayed"]):
        raise RuntimeError("T09 manifest identity mismatch.")
    with tempfile.TemporaryDirectory(prefix="wsp-t09-release-") as tmp:
        folder = Path(tmp)
        for name in names:
            source = hf_hub_download(SRC, "round-09/" + name, revision=source_rev)
            shutil.copyfile(source, folder / name)
        if not any((folder / n).exists() for n in ("LICENSE", "LICENSE.txt", "LICENSE-MODEL")):
            shutil.copyfile(hf_hub_download(BASE, "LICENSE", revision=REV), folder / "LICENSE")
        # No manifests with prompts, archives, or eval products are copied.
        verify_tensors(folder, manifest)
        shutil.copyfile(CARD, folder / "README.md")
        (folder / "verification.json").write_text(json.dumps({
            "base_model": BASE, "base_revision": REV, "patch_sha256": PATCH,
            "changed_values": manifest["changed"], "percent": manifest["percent"],
            "tensor_hashes_verified": len(manifest["hashes"]),
            "source_revision": source_rev, "tensor_sha256": manifest["hashes"]
        }, indent=2) + "\n")
        # New repository only: never expose a repo with unknown prior history.
        api.create_repo(DEST, private=True, exist_ok=False, repo_type="model")
        commit = api.upload_folder(repo_id=DEST, folder_path=folder, repo_type="model",
                                   commit_message="Upload verified T09 BF16 research checkpoint and model card")
        if not api.model_info(DEST).private:
            raise RuntimeError("Destination unexpectedly public.")
        revision = commit.oid
        remote_verify(api, folder, revision)
        if api.model_info(DEST).sha != revision:
            raise RuntimeError("Destination changed during verification.")
        if args.publish:
            api.update_repo_settings(DEST, private=False, repo_type="model")
            info = HfApi(token=False).model_info(DEST, revision=revision)
            if info.private or not api.model_info(SRC).private:
                raise RuntimeError("Visibility check failed.")
            print("PUBLIC RELEASE VERIFIED:", "https://huggingface.co/" + DEST, flush=True)
        else:
            print("Verified private staging repo:", "https://huggingface.co/" + DEST, flush=True)

if __name__ == "__main__":
    main()
