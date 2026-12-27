"""Runs tools/run_v21.py, then re-runs every (protocol, model) still missing from predictions_<tag>/plan.json in its own
process, one model at a time, so that one out-of-memory or CUDA failure never loses other results.

    python tools/run_v21_safe.py CONFIG [any run_v21.py option]  [--retries 2]
Writes predictions_<tag>/missing.json listing what is still missing at the end (empty list = complete run).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _opt(argv, name, default):
    return argv[argv.index(name) + 1] if name in argv else default


def missing(pred: Path):
    plan = json.loads((pred / "plan.json").read_text()) if (pred / "plan.json").exists() else []
    return [p for p in plan if not (pred / p["protocol"] / f"{p['fold']}__{p['model']}__s{p['seed']}.pkl").exists()]


def main():
    argv = sys.argv[1:]
    retries = int(_opt(argv, "--retries", 2))
    if "--retries" in argv:
        i = argv.index("--retries"); del argv[i:i + 2]
    tag = _opt(argv, "--tag", "v21")
    pred = ROOT / f"predictions_{tag}"
    cmd = [sys.executable, str(ROOT / "tools" / "run_v21.py")] + argv
    subprocess.run(cmd + ["--plan_only"], check=False)                 # write the full plan first
    subprocess.run(cmd, check=False)
    for r in range(retries):
        miss = missing(pred)
        if not miss:
            break
        combos = sorted({(m["protocol"], m["model"]) for m in miss})
        print(f"retry {r + 1}: {len(miss)} predictions missing in {len(combos)} (protocol, model) pairs", flush=True)
        for proto, model in combos:
            base = [a for a in argv]
            if "--protocols" in base:
                i = base.index("--protocols"); del base[i:i + 2]
            if "--only" in base:
                i = base.index("--only"); del base[i:i + 2]
            subprocess.run([sys.executable, str(ROOT / "tools" / "run_v21.py")] + base +
                           ["--protocols", proto, "--only", model], check=False)
    miss = missing(pred)
    (pred / "missing.json").write_text(json.dumps(miss, indent=0))
    print("complete" if not miss else f"STILL MISSING: {len(miss)} predictions (see {pred / 'missing.json'})")


if __name__ == "__main__":
    main()
