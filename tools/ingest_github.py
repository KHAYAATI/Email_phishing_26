"""Parse, hash and audit the GitHub sources (Phishing Pot, PhishFuzzer) against the development pool.
Requires the leakage audit (run_all.py --phases C D) to have produced data/processed/minhash_cache.pkl.
    python tools/ingest_github.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.acquisition.github_sources import build_external  # noqa: E402

ext, man = build_external(ROOT, ROOT / "data" / "processed" / "minhash_cache.pkl", ROOT / "data" / "raw" / "github")
ext.to_pickle(ROOT / "data" / "processed" / "external_github.pkl")
(ROOT / "data" / "manifests" / "external_github_manifest.json").write_text(json.dumps(man, indent=1, default=str))
print(json.dumps(man["counts"], indent=1))
