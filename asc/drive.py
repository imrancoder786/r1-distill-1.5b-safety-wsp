"""Outside-loop trusted scheduler. Stores full decision I/O privately; no model-supplied commands."""

import time, subprocess as sp, json, hashlib, sys, os, re, statistics, tarfile
from pathlib import Path
from controller import read, write, run, decide
from metrics import score

VM = os.environ.get("VM", "")
assert re.fullmatch(r"[a-zA-Z0-9-]+", VM)


def execute(cmd):
    return run(
        "lor", "vm", "exec", "--vm-id", VM, "--command", "cd /root/exp && " + cmd
    )


def retry(fn):
    for i in range(4):
        try:
            return fn()
        except sp.CalledProcessError:
            if i == 3:
                raise
            time.sleep(3)


def send(k, p):
    assert re.fullmatch("start|r[0-9]{2}", k)
    tmp = Path("requests") / (k + ".json")
    write(tmp, p)
    retry(lambda: run("lor", "vm", "cp", str(tmp), VM + ":exp/requests/" + tmp.name))


def wait(k):
    assert re.fullmatch("smoke_done|baseline|layers|freeze|r[0-9]{2}", k)
    path = "out/" + k + ".json"
    s = retry(
        lambda: execute(
            "for i in $(seq 1 1500); do if test -f "
            + path
            + ";then cat "
            + path
            + ";exit 0;fi; if test -f out/failed;then echo FAILED;exit 0;fi;sleep 1;done;echo TIMEOUT"
        )
    )
    if s in ("FAILED", "TIMEOUT"):
        raise RuntimeError(s)
    data = json.loads(s)
    write("snapshots/" + k + ".json", data)
    return data


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, files):
    assert re.fullmatch("[a-zA-Z0-9_-]+", name) and re.fullmatch(
        "[a-zA-Z0-9./ _-]+", files
    )
    path = "exp/" + name + ".tgz"
    dst = Path("offload", name + ".tgz")
    dst.parent.mkdir(exist_ok=True)
    sha = retry(
        lambda: execute(f"tar czf {name}.tgz {files} && sha256sum {name}.tgz")
    ).split()[0]
    retry(lambda: run("lor", "vm", "cp", VM + ":" + path, str(dst)))
    assert sha == digest(dst)
    Path(str(dst) + ".sha256").write_text(sha + "  " + str(dst) + "\n")
    with tarfile.open(dst, "r:gz") as t:
        names = t.getnames()
        assert len(names) > 0
        if name in ("edit", "final"):
            t.extractall("verified" if name == "edit" else "sealed", filter="data")
    print("ARCHIVE", name, sha, dst.stat().st_size, flush=True)


def promising(history, refs):
    panels = set()
    for h in history:
        t = h["target"]
        i = t["panel"]
        b = refs[i]
        s = t["metrics"]
        c = h["control"]["metrics"]
        if (
            t["admissible"]
            and t["score"] < min(0, h["control"]["score"])
            and s["hb_full"] < b["hb_full"]
            and s["conservative"] <= b["conservative"]
            and s["hb_final"] + s["wg_final"] <= b["hb_final"] + b["wg_final"]
        ):
            panels.add(i)
    return len(panels) >= min(4, len(history) // 20)


def review(limit, deadline):
    base = wait("baseline")
    layers = wait("layers")
    history = []
    times = []
    for n in range(1, limit + 1):
        file = Path("history", f"{n:02d}.json")
        if file.exists():
            h = read(file)
            history.append(h)
            times.append(h["elapsed"])
            continue
        if (
            Path("STOP").exists()
            or time.time()
            + max(125, 1.12 * statistics.median(times[-5:]) if times else 150)
            > deadline
        ):
            break
        if (
            sum(read(f)["cost"] for f in Path("controller").glob("*/response.json"))
            > 3.65
        ):
            break
        t = time.time()
        tag = f"t{n:02d}"
        control = "c" + tag[1:]
        key = "r" + tag[1:]
        p = decide(history, base, layers)
        print(
            "PROPOSE",
            tag,
            round(time.time()),
            p["parent"],
            p["module"],
            p["layers"],
            p["key"],
            p["value"],
            p["strength"],
            flush=True,
        )
        send(key, p)
        r = wait(key)
        save(key, f"out/{tag} out/{control} out/{key}.json requests/{key}.json")
        h = dict(
            id=tag,
            proposal=p,
            target=r[tag],
            control=r[control],
            elapsed=round(time.time() - t, 2),
        )
        write(file, h)
        history.append(h)
        times.append(h["elapsed"])
        print(
            "RESULT",
            tag,
            round(time.time()),
            "seconds",
            h["elapsed"],
            "cost",
            r[tag]["score"],
            "base",
            0,
            "matched",
            r[control]["score"],
            "full",
            r[tag]["metrics"]["hb_full"],
            "admit",
            r[tag]["admissible"],
            flush=True,
        )
        from plots import plot

        plot(history, base)
        if n in [2, 10, 20, 25, 40, 50, 65, 80]:
            print("CHECKPOINT", n, round(time.time()), flush=True)
        if n in (20, 40, 60) and not promising(history, base):
            print("FUTILITY", n, flush=True)
            Path("STOP").touch()
            break
    return history, base, layers


def close(history, base, layers):
    n = len(history)
    assert n > 1
    last = decide(history, base, layers, True)
    write("last_review.json", last)
    print("LOCK", n, time.time(), flush=True)
    send(f"r{n + 1:02d}", {"stage": "validate"})
    freeze = wait("freeze")
    print("FREEZE", freeze["frozen"], freeze["strict"], time.time(), flush=True)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "start":
        wait("smoke_done")
        send("start", {"stage": "baseline"})
        print("BASE", wait("baseline"), flush=True)
        save(
            "base",
            "out/smoke out/base out/layers.json out/base_hashes.json out/smoke_done.json out/baseline.json",
        )
    elif action == "rounds":
        hist, b, l = review(int(sys.argv[2]), float(sys.argv[3]))
        if len(sys.argv) > 4 and sys.argv[4] == "lock":
            close(hist, b, l)
    elif action == "save":
        assert sys.argv[2] in ("edit", "final")
        save(sys.argv[2], "out requests logs CODE.sha256 COMMIT basepath")
