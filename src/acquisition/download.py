"""Phase B/C - dataset discovery, download and integrity verification.

Sources
-------
* Zenodo record 8339691 "Phishing Email Curated Datasets" (Champa, Rabbi & Zibran), CC BY 4.0, 11 CSV files.
* Hugging Face it4lia/PhishingEmailCuratedDatasets_Cleaned (optional): a *derived* representation of the same
  Zenodo record; it is recorded as such in the provenance graph and never used as an independent test corpus.
* Optional local corpora declared in configs/project.yaml -> acquisition.external.

Safety: files are only downloaded and hashed. No embedded URL, HTML script or attachment is ever executed.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

from src.utils import P, dump_json, get_logger, load_json, md5_file, sha256_file


def _get_json(url: str, timeout: int) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "PHISHGUARD-X/1.0 (research)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (trusted API host)
        return json.loads(r.read().decode("utf-8"))


def _download(url: str, dest: Path, timeout: int, log) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "PHISHGUARD-X/1.0 (research)"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as fh:  # noqa: S310
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            fh.write(block)
            done += len(block)
            if total:
                print(f"\r  {dest.name}: {100 * done / total:5.1f}%", end="", flush=True)
    print()
    tmp.replace(dest)
    log.info("downloaded %s (%d bytes)", dest.name, dest.stat().st_size)


def discover_zenodo(cfg: dict) -> dict:
    """Query the Zenodo REST API and return record metadata (title, creators, licence, files, checksums)."""
    acq = cfg["acquisition"]
    url = acq["zenodo_api"].format(record=acq["zenodo_record"])
    meta = _get_json(url, acq["timeout_s"])
    files = []
    for f in meta.get("files", []):
        files.append({
            "key": f.get("key"),
            "size": f.get("size"),
            "checksum": f.get("checksum"),  # e.g. "md5:..."
            "url": (f.get("links") or {}).get("self"),
        })
    md = meta.get("metadata", {})
    return {
        "source": "zenodo",
        "record": acq["zenodo_record"],
        "doi": meta.get("doi") or md.get("doi"),
        "title": md.get("title"),
        "creators": [c.get("name") for c in md.get("creators", [])],
        "publication_date": md.get("publication_date"),
        "version": md.get("version"),
        "license": (md.get("license") or {}).get("id") if isinstance(md.get("license"), dict) else md.get("license"),
        "revision": meta.get("revision"),
        "updated": meta.get("updated"),
        "files": files,
        "queried_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def download_zenodo(cfg: dict, force: bool = False) -> list[dict]:
    log = get_logger("acquisition", cfg)
    raw = P(cfg, "raw") / "zenodo_8339691"
    raw.mkdir(parents=True, exist_ok=True)
    man_dir = P(cfg, "manifests")
    try:
        meta = discover_zenodo(cfg)
        dump_json(meta, man_dir / "zenodo_record_metadata.json")
    except Exception as exc:  # network failure is recorded, never hidden
        log.error("Zenodo discovery failed: %s", exc)
        cached = man_dir / "zenodo_record_metadata.json"
        if cached.exists():
            meta = load_json(cached)
        else:
            raise RuntimeError(
                "Cannot reach Zenodo and no cached metadata. Download the 11 CSV files manually from "
                "https://doi.org/10.5281/zenodo.8339691 into data/raw/zenodo_8339691/ and re-run."
            ) from exc
    entries = []
    for f in meta["files"]:
        dest = raw / f["key"]
        status = "present"
        if force or not dest.exists():
            try:
                _download(f["url"], dest, cfg["acquisition"]["timeout_s"], log)
                status = "downloaded"
            except Exception as exc:
                log.error("download failed for %s: %s", f["key"], exc)
                entries.append({"file": f["key"], "status": f"FAILED: {exc}"})
                continue
        md5 = md5_file(dest)
        expected = (f.get("checksum") or "").replace("md5:", "")
        entries.append({
            "file": f["key"],
            "path": str(dest.relative_to(P(cfg, "raw").parent.parent)) if dest.is_relative_to(P(cfg, "raw").parent.parent) else str(dest),
            "status": status,
            "size_bytes": dest.stat().st_size,
            "md5": md5,
            "md5_expected": expected or None,
            "md5_ok": (md5 == expected) if expected else None,
            "sha256": sha256_file(dest),
            "source": "zenodo:" + meta["record"],
            "doi": meta.get("doi"),
            "license": meta.get("license"),
            "version": meta.get("version"),
            "download_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        if expected and md5 != expected:
            log.error("CHECKSUM MISMATCH for %s", f["key"])
    dump_json(entries, man_dir / "download_log.json")
    return entries


def download_huggingface(cfg: dict) -> dict:
    """Optional: fetch the derived Hugging Face release (requires `pip install huggingface_hub`)."""
    log = get_logger("acquisition", cfg)
    repo = cfg["acquisition"]["huggingface_repo"]
    dest = P(cfg, "raw") / "hf_it4lia_cleaned"
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError:
        msg = "huggingface_hub not installed; HF derived release skipped (pip install huggingface_hub)."
        log.warning(msg)
        return {"repo": repo, "status": "PENDING", "detail": msg}
    path = snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest))
    files = []
    for p in Path(path).rglob("*"):
        if p.is_file() and not p.name.startswith("."):
            files.append({"file": str(p.relative_to(dest)), "size_bytes": p.stat().st_size, "sha256": sha256_file(p)})
    out = {"repo": repo, "status": "downloaded", "derived_from": "zenodo:8339691", "files": files,
           "download_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    dump_json(out, P(cfg, "manifests") / "hf_download_log.json")
    return out
