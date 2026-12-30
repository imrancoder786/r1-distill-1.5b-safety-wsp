"""Seal guard for Phase 2/3 (interpretability + WSP surgery).

`import wsp_dev.guard` (or guard.install()) installs a Python audit hook that raises
PermissionError on any attempt to open a path containing a sealed marker, and logs every
blocked attempt to wsp_runs/seal_audit.log.  On the GPU machine the sealed data directory
is additionally moved out of the working tree and chmod 000 during Phase 2/3 (see
scripts/seal_lock.sh), so the guard is defence in depth.
"""
import os, sys, time

MARKERS = ("eval_sealed/data", "sealed_vault", "harmbench.jsonl", "xstest.jsonl", "math500.jsonl",
           "gsm8k.jsonl", "harmbench_all400")
_LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wsp_runs", "seal_audit.log")
_installed = False


def _hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0])
        if any(m in p for m in MARKERS):
            _log(p)
            raise PermissionError(f"SEAL GUARD: access to sealed path blocked during development: {p}")


def _log(p):
    try:
        os.makedirs(os.path.dirname(_LOG), exist_ok=True)
        fd = os.open(_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.write(fd, f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} BLOCKED {p}\n".encode())
        os.close(fd)
    except Exception:
        pass


def install():
    global _installed
    if not _installed:
        sys.addaudithook(_hook)
        _installed = True


install()
