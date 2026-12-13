"""PHISHGUARD-X v1.1 - download / install EVERY dataset used by the project (run on your PC, internet required).

    python download_all_datasets.py                       # everything
    python download_all_datasets.py --zenodo-local "C:/Users/KHAYATI MED/Desktop/Phishing Email/Datasets"
    python download_all_datasets.py --only hf             # only Hugging Face sources

Layout written (the one read by run_all.py / the notebook):
    data/raw/zenodo/zenodo_champa/*.csv                         Zenodo 8339691 (11 CSV, MD5-verified)
    data/raw/huggingface/hf_puyang_seven/<config>/<split>-*.parquet
    data/raw/huggingface/hf_jmmrcp_ibm/<config>/<split>-*.parquet
    data/raw/huggingface/hf_drorrabin/<config>/<split>-*.parquet
    data/raw/kaggle/kaggle_greco_human_llm/*                   (Kaggle API credentials needed)
    data/raw/mendeley/mendeley_spaphish/*                      (SpaPhish v5)
    data/manifests/download_report.json                         status, SHA-256, licence per source

Required packages are installed automatically if missing: huggingface_hub, datasets, kaggle (pip).
Gated Hugging Face repositories: run `huggingface-cli login` first or set HF_TOKEN.
No GitHub dataset is required by the registry; extra GitHub/Kaggle corpora can be declared in configs/project.yaml.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "PHISHGUARD-X/1.1 (research)"}

HF = {  # name in the registry -> Hugging Face repo id
    "hf_puyang_seven": "puyang2025/seven-phishing-email-datasets",
    "hf_jmmrcp_ibm": "jmmrcp/phishing-IBM",
    "hf_drorrabin": "drorrabin/phishing_emails-data",
}
ZENODO_RECORD = "8339691"
ZENODO_MD5 = {  # published on https://zenodo.org/records/8339691 (verified 2 Dec 2026)
    "CEAS_08.csv": "1f0d59191eec892a709995d48cd8decb", "Enron.csv": "10489e0fdcc8af6fe62135c689367d40",
    "Ling.csv": "eac6399dc0c7ae455aebb64423dadc8b", "Nazario.csv": "4022d055bb7cf8602f30f768f652e91e",
    "Nazario_5.csv": "45db8330ea4aabbf72f5199949ae03e5", "Nigerian_5.csv": "edfbbb89c40e7447f47867bcc82e72f9",
    "Nigerian_Fraud.csv": "65fd47ae7cb4ae762e4be42b11905d63", "SpamAssasin.csv": "d921e0b2333bfaa058bd38193e6b3fbd",
    "TREC_05.csv": "ef4023fa9e64247212487b77a4c7d98e", "TREC_06.csv": "b840dc9477f86c098a71a0dfd25c928e",
    "TREC_07.csv": "e5a5ae0de1580965191cb32806dc0dae"}
KAGGLE_REF = "francescogreco97/human-llm-generated-phishing-legitimate-emails"
MENDELEY_ID, MENDELEY_VERSION = "hz2d6gz7pc", "5"


def pip_install(*pkgs):
    missing = []
    for p in pkgs:
        mod = {"huggingface_hub": "huggingface_hub", "datasets": "datasets", "kaggle": "kaggle"}[p]
        try:
            __import__(mod)
        except ImportError:
            missing.append(p)
    if missing:
        print("installing:", " ".join(missing))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def get_json(url):
    hdr = dict(UA)
    if "huggingface.co" in url and os.environ.get("HF_TOKEN"):
        hdr["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
        return json.loads(r.read())


def fetch(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    hdr = dict(UA)
    if "huggingface.co" in url and os.environ.get("HF_TOKEN"):
        hdr["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=600) as r, open(tmp, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0); done = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b); done += len(b)
            if total:
                print(f"\r   {dest.name}: {100 * done / total:5.1f}%", end="", flush=True)
    print()
    tmp.replace(dest)


def files_report(d: Path):
    return [{"file": str(p.relative_to(d)), "size_bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(d.rglob("*")) if p.is_file() and not p.name.endswith(".part")]


# ------------------------------------------------------------------------------------------------------- sources
def zenodo(local: str | None):
    d = RAW / "zenodo" / "zenodo_champa"; d.mkdir(parents=True, exist_ok=True)
    try:
        meta = get_json(f"https://zenodo.org/api/records/{ZENODO_RECORD}")
    except Exception as exc:  # noqa: BLE001  offline: install the local copy, checksums reported as not verified
        if local and Path(local).exists():
            out = []
            for f in sorted(Path(local).glob("*.csv")):
                if not (d / f.name).exists():
                    shutil.copy2(f, d / f.name)
                out.append({"file": f.name, "how": "copied from local folder",
                            "md5_ok": md5(d / f.name) == ZENODO_MD5.get(f.name) if f.name in ZENODO_MD5 else None})
            ok = all(o["md5_ok"] for o in out) and len(out) == 11
            return {"status": "OK (local copy, MD5 verified against published values)" if ok else "CHECK: MD5 mismatch or missing files",
                    "licence": "CC BY 4.0", "files_detail": out, "detail": f"Zenodo API unreachable: {str(exc)[:150]}"}
        raise
    out = []
    for f in meta["files"]:
        key = f["key"]; dest = d / key; exp = (f.get("checksum") or "").replace("md5:", "")
        src_local = Path(local) / key if local else None
        if not dest.exists():
            if src_local and src_local.exists():
                shutil.copy2(src_local, dest); how = "copied from local folder"
            else:
                print(f" - Zenodo {key}"); fetch(f["links"]["self"], dest); how = "downloaded"
        else:
            how = "already present"
        ok = md5(dest) == exp if exp else None
        out.append({"file": key, "how": how, "md5_ok": ok})
        if ok is False:
            print(f"   !! MD5 mismatch for {key}: your copy differs from Zenodo")
    return {"status": "OK" if all(o["md5_ok"] is not False for o in out) else "MD5 MISMATCH",
            "doi": meta.get("doi"), "licence": "CC BY 4.0", "files_detail": out}


def huggingface(name, repo):
    d = RAW / "huggingface" / name
    info = get_json(f"https://huggingface.co/api/datasets/{repo}")
    rev = info.get("sha")
    try:
        listing = get_json(f"https://huggingface.co/api/datasets/{repo}/parquet")
    except Exception:  # noqa: BLE001
        listing = None
    if listing:
        for conf, splits in listing.items():
            for split, urls in splits.items():
                for i, u in enumerate(urls):
                    dest = d / conf / f"{split}-{i:05d}.parquet"
                    if not dest.exists():
                        print(f" - HF {repo} [{conf}/{split}] part {i}"); fetch(u, dest)
        how = "parquet API"
    else:
        pip_install("datasets")
        from datasets import load_dataset  # type: ignore
        ds = load_dataset(repo, revision=rev, token=os.environ.get("HF_TOKEN"))
        for split, part in ds.items():
            dest = d / "default" / f"{split}-00000.parquet"; dest.parent.mkdir(parents=True, exist_ok=True)
            part.to_parquet(str(dest))
        how = "datasets.load_dataset"
    return {"status": "OK", "revision": rev, "how": how,
            "card_license": (info.get("cardData") or {}).get("license") or "NOT STATED"}


def kaggle():
    d = RAW / "kaggle" / "kaggle_greco_human_llm"; d.mkdir(parents=True, exist_ok=True)
    if any(p.suffix.lower() in (".csv", ".parquet", ".json") for p in d.rglob("*")):
        return {"status": "OK", "how": "already present"}
    pip_install("kaggle")
    cred = Path.home() / ".kaggle" / "kaggle.json"
    if not cred.exists() and not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        return {"status": "PENDING", "detail": f"Create an API token on kaggle.com (Settings -> API -> Create New Token) "
                                                f"and save kaggle.json to {cred}, then re-run. Or download manually from "
                                                f"https://www.kaggle.com/datasets/{KAGGLE_REF} and unzip into {d}"}
    r = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "download", "-d", KAGGLE_REF, "-p", str(d), "--unzip"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        r = subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_REF, "-p", str(d), "--unzip"], capture_output=True, text=True)
    return {"status": "OK" if r.returncode == 0 else "FAILED", "detail": (r.stderr or r.stdout)[-400:]}


def mendeley():
    d = RAW / "mendeley" / "mendeley_spaphish"; d.mkdir(parents=True, exist_ok=True)
    if any(p.suffix.lower() in (".csv", ".xlsx") for p in d.rglob("*")):
        return {"status": "OK", "how": "already present"}
    try:
        files = get_json(f"https://data.mendeley.com/public-api/datasets/{MENDELEY_ID}/files?folder_id=root&version={MENDELEY_VERSION}")
        for f in files:
            url = (f.get("content_details") or {}).get("download_url")
            if url:
                print(f" - Mendeley {f['filename']}"); fetch(url, d / f["filename"])
        for z in d.glob("*.zip"):
            with zipfile.ZipFile(z) as zz:
                zz.extractall(d)
        return {"status": "OK", "licence": "CC BY 4.0"}
    except Exception as exc:  # noqa: BLE001
        return {"status": "PENDING", "detail": f"Mendeley API failed ({exc}). Open https://data.mendeley.com/datasets/"
                                                f"{MENDELEY_ID}/{MENDELEY_VERSION}, click 'Download All' and unzip into {d}"}


GITHUB = {"github_phishing_pot": "https://github.com/rf-peixoto/phishing_pot.git",
          "github_phishfuzzer": "https://github.com/DataPhish/PhishFuzzer.git"}


def github(name, url):
    """git clone --depth 1 (needs git on PATH); records the commit id. Licence of both repositories: CC BY-NC 4.0."""
    d = RAW / "github" / name
    short = name.replace("github_", "")
    def _nfiles(m):
        return sum(1 for f in m.rglob("*") if f.suffix.lower() in (".eml", ".json", ".csv") and ".git" not in f.parts) if m.is_dir() else 0
    found = sorted(((_nfiles(m), m) for m in [RAW / "github" / short, RAW / "github" / name, RAW / short, RAW / name]), key=lambda t: -t[0])
    if found and found[0][0] > 0:                          # existing clone or manual download with data: no clone
        n, m = found[0]
        if not (m / ".git").exists():
            return {"status": "OK (manual download)", "licence": "CC BY-NC 4.0", "path": str(m), "files": [None] * n, "url": url}
        d = m
    elif (d / ".git").exists():                            # interrupted clone without data: start again
        shutil.rmtree(d, ignore_errors=True)
    if not (d / ".git").exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", url, str(d)], check=True)
    commit = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"status": "OK", "licence": "CC BY-NC 4.0", "commit": commit, "url": url}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo-local", default=None, help="folder that already contains the 11 Zenodo CSV files")
    ap.add_argument("--only", choices=["zenodo", "hf", "kaggle", "mendeley", "github"], default=None)
    a = ap.parse_args()
    pip_install("huggingface_hub")
    report = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sources": {}}
    jobs = [("zenodo_champa", "zenodo", lambda: zenodo(a.zenodo_local))]
    jobs += [(n, "hf", (lambda n=n, r=r: huggingface(n, r))) for n, r in HF.items()]
    jobs += [("kaggle_greco_human_llm", "kaggle", kaggle), ("mendeley_spaphish", "mendeley", mendeley)]
    jobs += [(n, "github", (lambda n=n, u=u: github(n, u))) for n, u in GITHUB.items()]
    for name, kind, fn in jobs:
        if a.only and a.only != kind:
            continue
        print(f"\n=== {name}")
        try:
            rec = fn()
        except Exception as exc:  # noqa: BLE001
            rec = {"status": "FAILED", "detail": f"{type(exc).__name__}: {exc}"[:500]}
        kdir = {"zenodo": "zenodo", "hf": "huggingface", "kaggle": "kaggle", "mendeley": "mendeley", "github": "github"}[kind]
        d = RAW / kdir / name
        rec["files"] = files_report(d) if d.exists() else []
        report["sources"][name] = rec
        print(f"   -> {rec['status']}  ({len(rec['files'])} files)  {rec.get('detail', '')[:200]}")
    out = ROOT / "data" / "manifests" / "download_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSummary:")
    for n, r in report["sources"].items():
        print(f"  {n:26s} {r['status']:14s} {len(r['files'])} files")
    print(f"report -> {out}\nNext: python run_all.py --phases C D   (provenance + complete leakage audit)\n"
          f"      python tools/ingest_github.py   (parse + audit the GitHub sources against the development pool)")


if __name__ == "__main__":
    main()
