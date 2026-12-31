"""Outside-loop authorized local WildGuard staging. Never send tokens to GPU or print URLs.
Use trusted local helper from the v1 operator or a local equivalent implementing fetch + tree.
"""

import os, sys, subprocess as sp, hashlib, time, math, tarfile, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

os.umask(0o077)
vm = sys.argv[1]
assert re.fullmatch("[a-zA-Z0-9-]+", vm)
REV = "cbba4823f3e8020e5a74a5e29bf85072def6f2ff"
home = Path.home()
st = home / "private_stage"
wg = st / "wildguard"


def execute(cmd):
    return sp.check_output(
        ["lor", "vm", "exec", "--vm-id", vm, "--command", cmd], text=True
    )


def send(f, d):
    for i in range(4):
        try:
            sp.check_output(["lor", "vm", "cp", str(f), vm + ":" + d], text=True)
            return
        except sp.CalledProcessError:
            if i == 3:
                raise
            time.sleep(3)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    assert not os.environ.get("HF_TOKEN")
    # Read the secret into the download subprocess only, never into a command argument.
    sp.run(
        [
            "bash",
            "-c",
            'set +x; HF_TOKEN="$(~/.lor/extensions/secure-paste/secret HF_TOKEN)" exec python3 "$1" "$2"',
            "stage",
            str(st / "stage_wildguard.py"),
            name,
        ],
        env={**os.environ, "WG_REV": REV},
        check=True,
    )


execute("mkdir -p /root/wildguard /root/wparts")
with tarfile.open("meta.tgz", "w:gz") as t:
    for f in wg.iterdir():
        if f.suffix in (".model", ".json"):
            t.add(f, arcname=f.name)
send("meta.tgz", "meta.tgz")
execute("tar xzf meta.tgz -C wildguard")
for no, prefix in [(1, "093f6d42cd8153a5"), (2, "99c175a4")]:
    name = f"model-{no:05d}-of-00002.safetensors"
    f = wg / name
    if execute(
        f"if test -f wildguard/{name}; then sha256sum wildguard/{name}; fi"
    ).startswith(prefix):
        continue
    if not f.exists():
        fetch(name)
    sha = digest(f)
    assert sha.startswith(prefix)
    chunk = 192 * 1024**2
    size = f.stat().st_size
    start = time.time()

    def one(i):
        piece = Path(f"part{no}_{i:04d}")
        with f.open("rb") as source, piece.open("wb") as part:
            source.seek(i * chunk)
            left = min(chunk, size - i * chunk)
            while left:
                b = source.read(min(left, 4 << 20))
                assert b
                part.write(b)
                left -= len(b)
        send(piece, "wparts/" + piece.name)
        piece.unlink()
        return i

    with ThreadPoolExecutor(5) as p:
        for i in p.map(one, range(math.ceil(size / chunk))):
            if i % 10 == 0:
                print("stage", no, i, round(time.time() - start), flush=True)
    result = execute(
        f"cat wparts/part{no}_* >wildguard/{name} && sha256sum wildguard/{name}"
    )
    assert result.startswith(sha)
    execute(f"rm wparts/part{no}_*")
    print("verified", name, sha, round(time.time() - start), flush=True)
    f.unlink()  # discard only the local staging copy after remote verification, never study outputs
execute(
    "cd wildguard && sha256sum * > /root/exp/logs/wildguard.sha256 && touch /root/exp/judge_ready"
)
