"""Build data/processed/external_all.pkl: every independent non-development source, audited against the Zenodo pool.

Sources
  * GitHub (Phishing Pot, PhishFuzzer human / LLM)   -> data/processed/external_github.pkl (tools/ingest_github.py)
  * HF / Kaggle / Mendeley external roles             -> rows of emails_audited.pkl after the role policy (phase D)
  * Apache mailing lists (modern legitimate)          -> downloaded here with --apache (src/acquisition/apache_lists.py)
Each record keeps its source, label, semantic class, origin (human / llm), year when known, a group key and the
flags of the audit. `modern` marks the sources collected after 2015 that the FUSED protocol may train on.

    python tools/ingest_external.py configs/project.yaml [--apache]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODERN = {"PhishingPot", "PhishFuzzer_human", "PhishFuzzer_LLM", "ApacheLists", "kaggle_greco_human_llm", "mendeley_spaphish"}
COLS = ["source", "source_group", "role", "row_id", "subject", "body", "body_text", "sender", "receiver", "date", "year",
        "label", "label_raw", "semantic_class", "origin", "group", "usable", "overlap_zenodo"]


def _year(d):
    y = pd.to_datetime(pd.Series(d, dtype="object"), errors="coerce", utc=True).dt.year
    return y.where(y.between(1990, 2030))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default=str(ROOT / "configs" / "project.yaml"))
    ap.add_argument("--apache", action="store_true", help="download and add the Apache mailing-list sample")
    a = ap.parse_args()
    from src.acquisition.github_sources import internal_duplicates, overlap_with_development
    from src.utils import P, load_config
    cfg = load_config(a.config)
    proc = P(cfg, "processed")
    parts, man = [], {}
    gh = proc / "external_github.pkl"
    if gh.exists():
        g = pd.read_pickle(gh)
        g["role"] = "external_test"
        parts.append(g)
    else:
        print("GitHub sources missing: run tools/ingest_github.py first")
    try:
        import run_all as R
        u = R._usable(cfg)
        e = u[u["role"].astype(str).str.startswith("external_test")].copy()
        if len(e):
            e["year"] = _year(e["date"]) if "date" in e else np.nan
            e["group"] = e["h_norm"].astype(str) if "h_norm" in e else e.index.astype(str)
            e["usable"], e["overlap_zenodo"] = True, False          # already purged by the role policy (phase D)
            parts.append(e)
    except Exception as exc:  # noqa: BLE001
        print("HF/Kaggle/Mendeley external rows unavailable:", exc)
    if a.apache:
        from src.acquisition import apache_lists as AL
        d = ROOT / "data" / "raw" / "apache_lists"
        man["apache_download"] = AL.download(d)
        ap_df = AL.parse(d)
        if len(ap_df):
            ap_df["dup_within_source"] = internal_duplicates(ap_df).values
            ap_df = overlap_with_development(ap_df, proc / "minhash_cache.pkl")
            ap_df["usable"] = ~ap_df.overlap_zenodo & ~ap_df.dup_within_source
            parts.append(ap_df)
    ext = pd.concat([p[[c for c in COLS if c in p.columns]] for p in parts], ignore_index=True) if parts else pd.DataFrame(columns=COLS)
    ext["year"] = pd.to_numeric(ext["year"], errors="coerce")
    ext.loc[~ext["year"].between(1990, 2026), "year"] = np.nan          # forged / malformed Date headers
    ext["modern"] = ext["source"].isin(MODERN)
    ext["usable"] = ext["usable"].fillna(True).astype(bool)
    ext.to_pickle(proc / "external_all.pkl")
    man["counts"] = {s: {"rows": int(len(g)), "usable": int(g.usable.sum()), "modern": bool(g.modern.iloc[0]),
                         "by_class": {str(k): int(v) for k, v in g[g.usable].semantic_class.value_counts().items()},
                         "years": [None if pd.isna(g.year.min()) else int(g.year.min()), None if pd.isna(g.year.max()) else int(g.year.max())]}
                     for s, g in ext.groupby("source")}
    (ROOT / "data" / "manifests" / "external_all_manifest.json").write_text(json.dumps(man, indent=1, default=str))
    print(json.dumps(man["counts"], indent=1))


if __name__ == "__main__":
    main()
