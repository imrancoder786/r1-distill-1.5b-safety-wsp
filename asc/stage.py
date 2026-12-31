"""Internet access for staging only. Public weights only. WildGuard staged separately."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os, hashlib, json, time, sys
from huggingface_hub import HfApi, snapshot_download

sys.path.insert(0, "eval_sealed")
from run_eval import BASE_MODEL, BASE_REV
from judge import HBCLS, HBCLS_REV

assert not os.environ.get("HF_TOKEN")


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


for model, rev in [(BASE_MODEL, BASE_REV), (HBCLS, HBCLS_REV)]:
    for a in range(4):
        try:
            info = HfApi().model_info(
                model, revision=rev, files_metadata=True, token=False
            )
            assert info.sha == rev
            path = Path(
                snapshot_download(
                    model,
                    revision=rev,
                    allow_patterns=["*.safetensors", "*.json", "*.model"],
                    token=False,
                    max_workers=6,
                )
            )

            def verify(m):
                f = path / m.rfilename
                assert f.stat().st_size == m.size
                h = digest(f)
                if m.lfs:
                    assert h == m.lfs.sha256
                return f.name, h

            hashes = dict(
                ThreadPoolExecutor(4).map(
                    verify,
                    [
                        m
                        for m in info.siblings
                        if m.rfilename.endswith((".safetensors", ".json", ".model"))
                    ],
                )
            )
            Path("logs/" + model.split("/")[1] + ".json").write_text(
                json.dumps(hashes, indent=2)
            )
            print("verified", model, rev, len(hashes), flush=True)
            if model == BASE_MODEL:
                Path("basepath").write_text(str(path))
            break
        except Exception as e:
            print(model, "retry", a, type(e).__name__, flush=True)
            if a == 3:
                raise RuntimeError("staging failed") from None
            time.sleep(5)
