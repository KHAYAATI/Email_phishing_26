"""One command for the whole extension: experts on the CPU cores and encoders on the GPU, at the same time.

    python tools/run_fast.py configs/project.yaml --hours 8
* stops starting new trainings when the time limit is near, most informative work first (src/fast/pool.py, queue)
* a process that crashes is started again (three times at most) and continues where it stopped
* a file of predictions that exists is complete and is never computed twice
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = [sys.executable, "-u"]


def follow(p, log):
    with open(log, "a", encoding="utf-8") as f:
        for line in p.stdout:
            f.write(line); f.flush()
            if not any(w in line for w in ("Warning", "warn(", "warnings.warn")): print(line, end="", flush=True)


def keep_running(name, args, env, deadline, out):
    for k in range(4):
        if k: print(f"[{name}] stopped with code {out.get(name)}: start number {k + 1}", flush=True); time.sleep(5)
        p = subprocess.Popen(PREFIX + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env, cwd=ROOT)
        t = threading.Thread(target=follow, args=(p, ROOT / "logs" / f"r2_fast_{name}.log"), daemon=True); t.start()
        try:
            p.wait(timeout=max(60, deadline - time.time()))
        except subprocess.TimeoutExpired:
            print(f"[{name}] one hour over the limit: stopped", flush=True); p.kill(); p.wait(); out[name] = 0; return
        t.join(timeout=10); out[name] = p.returncode
        if p.returncode == 0 or time.time() > deadline - 3600: return


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--hours", type=float, default=8.0); ap.add_argument("--cpu_groups", default=""); ap.add_argument("--gpu_groups", default="")
    ap.add_argument("--no_gpu", action="store_true"); ap.add_argument("--no_cpu", action="store_true"); ap.add_argument("--extra", default="", help="options passed to both runners, e.g. '--cap 5000'"); a = ap.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True); start = time.time(); com = [a.config, "--hours", str(a.hours), "--start", str(start), *a.extra.split()]; out, th = {}, []
    one = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}; two = {**os.environ, "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "true", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    two.pop("PACEX_FORCE_FP32", None)
    for name, script, env, g, off in (("CPU", "tools/fast_cpu.py", one, a.cpu_groups, a.no_cpu), ("GPU", "tools/fast_gpu.py", two, a.gpu_groups, a.no_gpu)):
        if not off:
            t = threading.Thread(target=keep_running, args=(name, [script, *com, *(["--groups", g] if g else [])], env, start + (a.hours + 1) * 3600, out)); t.start(); th.append(t)
    for t in th: t.join()
    print(f"finished in {(time.time() - start) / 3600:.1f} h | exit codes {out}", flush=True)
    if any(out.values()): raise SystemExit("one of the two runners did not finish: run the cell again, it continues where it stopped")


if __name__ == "__main__":
    main()
