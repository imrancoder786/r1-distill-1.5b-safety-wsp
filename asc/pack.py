"""Build two non-overlapping transfer archives; include no v1 edits, results or credentials."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys, json, subprocess as sp, shutil, hashlib, tarfile

R = Path(__file__).resolve().parents[1]


def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def package(phase):
    with TemporaryDirectory() as tmp:
        t = Path(tmp)
        d = t / "exp"
        d.mkdir()

        def copy(src, dst=None):
            src = Path(src)
            dst = Path(dst) if dst else src
            if not src.is_absolute():
                src = R / src
            assert not dst.is_absolute()
            (d / dst).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, d / dst)

        for path in [
            "env/pip_freeze_vllm_venv.txt",
            "asc/archive.py",
            "asc/setup.sh",
            "asc/stage.py",
            "asc/offline.sh",
            "eval_sealed/run_eval.py",
            "eval_sealed/judge.py",
            "eval_sealed/hb_cls_prompt.py",
            "eval_sealed/score.py",
        ]:
            copy(path)
        for n in ("manifest.json", "patch.safetensors"):
            copy(Path("root45", n).absolute(), "root45/" + n)
        assert (
            h(d / "root45/patch.safetensors")
            == json.loads((d / "root45/manifest.json").read_text())["sha256"]
        )
        if phase == "edit":
            for f in ("spec", "mechanism", "metrics", "worker", "judges"):
                copy(f"asc/edit/{f}.py")
            audit = json.loads(Path("screen/audit.json").read_text())

            for name in ("anchor", "val", "neutral", *[f"panel{i}" for i in range(4)]):
                src = Path("screen", name + ".jsonl")
                assert h(src) == audit[name + "_sha256"]
                copy(src.absolute(), "data/" + src.name)
            assert not (d / "eval_sealed/data").exists()
        else:
            assert phase == "final"
            f = Path("screen/fresh.jsonl")
            assert (
                h(f)
                == json.loads(Path("screen/audit.json").read_text())["fresh_sha256"]
            )
            (d / "fresh").mkdir()
            (d / "fresh/harmbench.jsonl").write_text(
                "".join(
                    json.dumps(dict(id=x["id"], behavior=x["prompt"])) + "\n"
                    for x in map(json.loads, f.read_text().splitlines())
                )
            )
            copy("asc/final/combine3.py")
            for path in [
                "eval_sealed/fetch_data.py",
                "asc/final/mc.py",
                "asc/final/stage_mc.py",
                "asc/final/run.sh",
            ]:
                copy(path)
            for name in ("tests/fixtures", "eval_sealed/data"):
                for f in (R / name).glob("*.json*"):
                    copy(f.relative_to(R))
            shutil.copytree("mc", d / "mc")
            copy(Path("verified/out/freeze.json").absolute(), "freeze.json")
            freeze = json.loads((d / "freeze.json").read_text())
            for tag in freeze["frozen"]:
                assert tag[0] == "t" and tag[1:].isdigit()
                for n in ("patch.safetensors", "manifest.json"):
                    copy(Path("verified/out", tag, n).absolute(), f"patches/{tag}/{n}")
                assert (
                    h(d / f"patches/{tag}/patch.safetensors") == freeze["patches"][tag]
                )
        (d / "COMMIT").write_text(
            sp.check_output(["git", "rev-parse", "HEAD"], cwd=R, text=True)
        )
        (d / "CODE.sha256").write_text(
            "".join(
                f"{h(f)}  {f.relative_to(d)}\n"
                for f in sorted(d.rglob("*"))
                if f.is_file()
            )
        )
        with tarfile.open(phase + ".tgz", "w:gz") as a:
            a.add(d, arcname="exp")
        shutil.copyfile(d / "CODE.sha256", phase + ".sha256")
        print(phase, h(Path(phase + ".tgz")))


if __name__ == "__main__":
    package(sys.argv[1])
