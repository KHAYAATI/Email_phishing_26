"""Multi-source acquisition for the dataset registry in configs/project.yaml -> sources.

Each source is downloaded into data/raw/<kind>/<name>/ and every file is hashed (SHA-256). Original identifiers
(file names, Hugging Face split names, per-row source columns, row numbers) are preserved. Sources that cannot be
downloaded automatically (Kaggle without credentials, Mendeley API changes) are reported as PENDING with the exact
manual action; nothing is silently skipped.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

from src.utils import P, dump_json, get_logger, sha256_file

UA = {"User-Agent": "PHISHGUARD-X/1.0 (research; provenance audit)"}


def _headers(url):
    h = dict(UA)
    if "huggingface.co" in url and os.environ.get("HF_TOKEN"):   # gated datasets (e.g. drorrabin): huggingface-cli login / HF_TOKEN
        h["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    return h


def _get(url, timeout=120):
    with urllib.request.urlopen(urllib.request.Request(url, headers=_headers(url)), timeout=timeout) as r:  # noqa: S310
        return r.read()


def _fetch(url, dest: Path, timeout=300):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=_headers(url)), timeout=timeout) as r, open(tmp, "wb") as fh:  # noqa: S310
        shutil.copyfileobj(r, fh, 1 << 20)
    tmp.replace(dest)


def source_dir(cfg, src) -> Path:
    return P(cfg, "raw") / src["kind"] / src["name"]


def _record(cfg, src, files, status, detail="", extra=None):
    rec = {"name": src["name"], "kind": src["kind"], "url": src.get("url"), "licence": src.get("licence"),
           "role": src["role"], "status": status, "detail": detail,
           "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "files": [{"file": str(f.relative_to(source_dir(cfg, src))), "size_bytes": f.stat().st_size,
                      "sha256": sha256_file(f)} for f in files]}
    rec.update(extra or {})
    return rec


def _existing(cfg, src):
    d = source_dir(cfg, src)
    return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in
                  (".csv", ".tsv", ".json", ".jsonl", ".parquet", ".xlsx", ".txt", ".pdf", ".zip")) if d.exists() else []


# ------------------------------------------------------------------------------------------------ per kind
def get_zenodo(cfg, src):
    local = src.get("local_dir")
    if local and "<VOUS>" not in local and Path(local).exists():
        return _zenodo_from_local(cfg, src, Path(local))
    from src.acquisition.download import download_zenodo
    c = dict(cfg); c["acquisition"] = dict(cfg["acquisition"], zenodo_record=src["record"])
    entries = download_zenodo(c)
    d = P(cfg, "raw") / "zenodo_8339691"
    tgt = source_dir(cfg, src)
    tgt.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.csv"):  # keep originals untouched; link/copy into the registry layout
        t = tgt / f.name
        if not t.exists():
            try:
                os.link(f, t)
            except OSError:
                shutil.copy2(f, t)
    bad = [e for e in entries if e.get("md5_ok") is False or str(e.get("status", "")).startswith("FAILED")]
    return _record(cfg, src, _existing(cfg, src), "FAILED" if bad else "OK", json.dumps(bad)[:500],
                   {"zenodo_entries": entries})


def _zenodo_from_local(cfg, src, local: Path):
    """Use the user's local copy of the 11 CSV files; verify them against the Zenodo MD5 checksums when online."""
    from src.utils import md5_file
    tgt = source_dir(cfg, src); tgt.mkdir(parents=True, exist_ok=True)
    try:
        from src.acquisition.download import discover_zenodo
        c = dict(cfg); c["acquisition"] = dict(cfg["acquisition"], zenodo_record=src["record"])
        meta = discover_zenodo(c); expected = {f["key"]: (f["checksum"] or "").replace("md5:", "") for f in meta["files"]}
        dump_json(meta, P(cfg, "manifests") / "zenodo_record_metadata.json")
    except Exception:  # noqa: BLE001  offline: fall back to the published MD5 values stored in the config
        expected = dict(src.get("md5") or {})
    checks = []
    for f in sorted(local.glob("*.csv")):
        t = tgt / f.name
        if not t.exists():
            shutil.copy2(f, t)
        md5 = md5_file(t)
        checks.append({"file": f.name, "md5": md5, "md5_expected": expected.get(f.name),
                       "md5_ok": (md5 == expected[f.name]) if f.name in expected else "NOT VERIFIED (offline)"})
    missing = sorted(set(expected) - {c["file"] for c in checks})
    bad = [c for c in checks if c["md5_ok"] is False]
    status = "FAILED" if bad or missing else "OK"
    return _record(cfg, src, _existing(cfg, src), status, json.dumps({"bad_md5": bad, "missing": missing})[:800],
                   {"local_dir": str(local), "checksums": checks})


def get_huggingface(cfg, src):
    repo = src["repo"]; d = source_dir(cfg, src)
    if _existing(cfg, src):
        return _record(cfg, src, _existing(cfg, src), "OK (local copy)")
    info = json.loads(_get(f"https://huggingface.co/api/datasets/{repo}"))
    revision = info.get("sha")
    try:  # auto-converted parquet listing: {config: {split: [urls]}}
        listing = json.loads(_get(f"https://huggingface.co/api/datasets/{repo}/parquet"))
    except Exception:  # noqa: BLE001
        listing = None
    if listing:
        for conf, splits in listing.items():
            for split, urls in splits.items():
                for i, u in enumerate(urls):
                    dest = d / conf / f"{split}-{i:05d}.parquet"
                    if not dest.exists():
                        _fetch(u, dest)
    else:
        try:
            from huggingface_hub import snapshot_download  # type: ignore
            snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(d), revision=revision,
                              token=os.environ.get("HF_TOKEN"))
        except ImportError:
            from datasets import load_dataset  # type: ignore   (as in the dataset cards)
            ds = load_dataset(repo, revision=revision, token=os.environ.get("HF_TOKEN"))
            for split, part in ds.items():
                dest = d / "default" / f"{split}-00000.parquet"; dest.parent.mkdir(parents=True, exist_ok=True)
                part.to_parquet(str(dest))
    return _record(cfg, src, _existing(cfg, src), "OK", extra={"revision": revision,
                                                                "card_license": (info.get("cardData") or {}).get("license")})


def get_kaggle(cfg, src):
    d = source_dir(cfg, src); d.mkdir(parents=True, exist_ok=True)
    if not _existing(cfg, src):
        if shutil.which("kaggle"):
            subprocess.run(["kaggle", "datasets", "download", "-d", src["ref"], "-p", str(d), "--unzip"], check=True)
        else:
            return _record(cfg, src, [], "PENDING",
                           f"Install the Kaggle API (pip install kaggle), put kaggle.json in %USERPROFILE%\\.kaggle\\ "
                           f"(or download manually from {src['url']}) and unzip the files into {d}")
    return _record(cfg, src, _existing(cfg, src), "OK")


def get_mendeley(cfg, src):
    d = source_dir(cfg, src); d.mkdir(parents=True, exist_ok=True)
    if not _existing(cfg, src):
        ds_id, version = src["doi"].split("/")[-1].split(".")[0], src["doi"].split(".")[-1]
        try:
            files = json.loads(_get(f"https://data.mendeley.com/public-api/datasets/{ds_id}/files?folder_id=root&version={version}"))
            for f in files:
                url = (f.get("content_details") or {}).get("download_url")
                if url:
                    _fetch(url, d / f["filename"])
        except Exception as exc:  # noqa: BLE001
            return _record(cfg, src, [], "PENDING", f"Mendeley API failed ({exc}); download 'Download All' from "
                                                    f"{src['url']} and unzip into {d}")
    return _record(cfg, src, _existing(cfg, src), "OK")


GETTERS = {"zenodo": get_zenodo, "huggingface": get_huggingface, "kaggle": get_kaggle, "mendeley": get_mendeley}


def acquire_all(cfg) -> list[dict]:
    log = get_logger("acquisition", cfg)
    out = []
    for src in cfg["sources"]:
        try:
            rec = GETTERS[src["kind"]](cfg, src)
        except Exception as exc:  # noqa: BLE001
            have = _existing(cfg, src)
            rec = _record(cfg, src, have, "OK (local copy; download failed)" if have else "FAILED", str(exc)[:500])
        log.info("%-26s %-34s %s (%d files)", src["name"], src["role"], rec["status"], len(rec["files"]))
        out.append(rec)
    dump_json(out, P(cfg, "manifests") / "acquisition_manifest.json")
    return out
