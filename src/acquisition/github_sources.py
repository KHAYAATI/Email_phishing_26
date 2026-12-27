"""Additional public sources hosted on GitHub (v2.0).

* Phishing Pot  (rf-peixoto/phishing_pot, CC BY-NC 4.0): real phishing e-mails received by long-exposed honeypot
  addresses, one .eml file per message, 2021-2026.  Single class (phishing).
* PhishFuzzer   (DataPhish/PhishFuzzer, CC BY-NC 4.0; Toth, Gruschka & Bisztray, CYBERSEC 2026): 3,300 human-written
  seed e-mails with three labels (Phishing / Spam / Valid, 2002-2026) and 19,800 LLM-generated entity/length
  variants of those seeds.

Both are cloned with git (commit recorded), parsed as text only (HTML stripped by regex, attachments ignored, URLs
never fetched), hashed (SHA-256 per file and per record) and audited against the development pool: a record whose
normalised text is identical to, or a MinHash near-duplicate (Jaccard >= 0.8) of, a Zenodo e-mail is flagged
`overlap_zenodo` and removed from every external evaluation.
"""
from __future__ import annotations

import email
import email.header
import email.policy
import hashlib
import json
import re
import subprocess
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.leakage.audit import MinHasher, normalise
from src.provenance.engine import extract_urls, strip_html

REPOS = {
    "phishing_pot": "https://github.com/rf-peixoto/phishing_pot.git",
    "PhishFuzzer": "https://github.com/DataPhish/PhishFuzzer.git",
}
ALIASES = {"phishing_pot": "github_phishing_pot", "PhishFuzzer": "github_phishfuzzer"}   # folder names used by download_all_datasets.py


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _n_files(p: Path) -> int:
    """Number of usable data files below p: Phishing Pot .eml files or PhishFuzzer JSON/CSV files."""
    if not p.is_dir():
        return 0
    return sum(1 for f in p.rglob("*") if f.suffix.lower() in (".eml", ".json", ".csv") and ".git" not in f.parts)


def _has_data(p: Path) -> bool:
    return _n_files(p) > 0


def clone(name: str, dest: Path) -> dict:
    """Reuse the existing copy that holds the most data files (clone or manual download), else git clone --depth 1.

    Candidates: data/raw/github/<name>, data/raw/github/<alias>, data/raw/<name>, data/raw/<alias>. A folder with a .git
    directory but no data files (an interrupted clone) is never chosen. A manual download is accepted without .git; its
    commit is then recorded as "manual download" with the date of its newest file.
    """
    cands = [dest / name, dest / ALIASES[name], dest.parent / name, dest.parent / ALIASES[name]]
    ranked = sorted(((_n_files(p), p) for p in cands if p.is_dir()), key=lambda t: -t[0])
    if ranked and ranked[0][0] > 0:
        path = ranked[0][1]
        if (path / ".git").exists():
            commit = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        else:
            newest = max((f.stat().st_mtime for f in path.rglob("*") if f.is_file()), default=0)
            commit = "manual download (files dated " + time.strftime("%Y-%m-%d", time.localtime(newest)) + ")"
        return {"name": name, "url": REPOS[name], "commit": commit, "path": str(path), "n_files": ranked[0][0]}
    path = dest / name
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", REPOS[name], str(path)], check=True)
    commit = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if not _has_data(path):
        raise RuntimeError(f"{name}: git clone finished without data files in {path}; download the repository manually")
    return {"name": name, "url": REPOS[name], "commit": commit, "path": str(path), "n_files": _n_files(path)}


def _payload_text(msg) -> tuple[str, int]:
    """Plain-text body if present, else HTML stripped to text; returns (text, n_attachments). Never renders."""
    plain, html, n_att = [], [], 0
    parts = msg.walk() if msg.is_multipart() else [msg]
    for p in parts:
        if p.is_multipart():
            continue
        disp = str(p.get("Content-Disposition") or "").lower()
        ctype = p.get_content_type()
        if "attachment" in disp:
            n_att += 1
            continue
        if ctype not in ("text/plain", "text/html"):
            continue
        try:
            raw = p.get_payload(decode=True) or b""
            txt = raw.decode(p.get_content_charset() or "utf-8", errors="replace")
        except (LookupError, AssertionError):
            txt = (p.get_payload(decode=True) or b"").decode("utf-8", errors="replace")
        (plain if ctype == "text/plain" else html).append(txt)
    hrefs = re.findall(r"(?i)href\s*=\s*[\"']?(https?://[^\"'\s>]+)", "\n".join(html))
    link_line = ("\n" + " ".join(dict.fromkeys(hrefs))) if hrefs else ""          # link targets kept as text
    if plain and sum(len(t.strip()) for t in plain) > 20:
        return "\n".join(plain) + link_line, n_att
    text = re.sub(r"\s+", " ", strip_html(re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", "\n".join(html))))
    return text + link_line, n_att


def parse_phishing_pot(path: Path) -> pd.DataFrame:
    rows = []
    files = [f for f in path.rglob("*.eml") if ".git" not in f.parts]          # clone, zip or e-mail folder alone
    if not files:
        raise FileNotFoundError(f"Phishing Pot: no .eml file below {path}")
    for f in sorted(files, key=lambda p: int(re.sub(r"\D", "", p.stem) or 0)):
        raw = f.read_bytes()
        try:
            m = email.message_from_bytes(raw, policy=email.policy.compat32)
        except Exception:  # noqa: BLE001
            continue
        body, n_att = _payload_text(m)
        hdr_html = raw.lower().count(b"<html")
        try:
            dt = parsedate_to_datetime(str(m.get("Date", ""))) if m.get("Date") else None
        except Exception:  # noqa: BLE001
            dt = None
        try:
            subj = str(email.header.make_header(email.header.decode_header(str(m.get("Subject", "") or ""))))
        except Exception:  # noqa: BLE001  (malformed encoded-words in real phishing headers)
            subj = str(m.get("Subject", "") or "")
        rows.append({"source": "PhishingPot", "source_group": "github_phishing_pot", "role": "external_test",
                     "row_id": f.stem, "subject": subj, "body": body, "sender": str(m.get("From", "") or ""),
                     "receiver": str(m.get("To", "") or ""), "date": dt.isoformat() if dt else "",
                     "year": dt.year if dt else np.nan, "urls": "", "label": 1, "label_raw": "phishing",
                     "semantic_class": "phishing", "origin": "human", "n_attachments": n_att, "has_html": int(hdr_html > 0),
                     "sha256_raw": sha256_bytes(raw), "group": f.stem})
    df = pd.DataFrame(rows)
    df["url_list"] = [" ".join(extract_urls(b)) for b in df.body]
    df["body_text"] = df["body"]
    return df


# ----------------------------------------------------------------------------------------- PhishFuzzer
_PF_LABEL = {"Phishing": (1, "phishing"), "Spam": (1, "spam"), "Valid": (0, "legitimate")}


def parse_phishfuzzer(path: Path) -> pd.DataFrame:
    out = []
    for fname, src, origin in (("PhishFuzzer_emails_original_seed_v1.json", "PhishFuzzer_human", "human"),
                               ("PhishFuzzer_emails_entity_rephrased_v1.json", "PhishFuzzer_LLM", "llm")):
        raw = (path / fname).read_bytes()
        for e in json.loads(raw):
            lab, sem = _PF_LABEL[e["Type"]]
            body = str(e.get("Body") or "")
            urls = e.get("URL") or ""
            urls = " ".join(urls) if isinstance(urls, list) else str(urls)
            if urls and urls.lower() not in ("none", "nan") and urls not in body:
                body = body + "\n" + urls                                     # link target kept as text, as in the corpora
            out.append({"source": src, "source_group": "github_phishfuzzer", "role": "external_test",
                        "row_id": str(e.get("No.")), "subject": str(e.get("Subject") or ""), "body": body,
                        "sender": str(e.get("Sender") or ""), "receiver": "", "date": str(e.get("Year") or ""),
                        "year": pd.to_numeric(e.get("Year"), errors="coerce"), "urls": urls, "label": lab,
                        "label_raw": e["Type"], "semantic_class": sem, "origin": origin,
                        "n_attachments": int(bool(e.get("File"))), "has_html": 0,
                        "seed_source": str(e.get("Source") or ""), "language": str(e.get("Language") or ""),
                        "entity_type": str(e.get("Entity_Type") or ""), "length_type": str(e.get("Length_Type") or ""),
                        "sha256_raw": sha256_bytes(json.dumps(e, sort_keys=True).encode()),
                        "group": f"pf::{e.get('Original_ID') if origin == 'llm' else e.get('No.')}"})
    df = pd.DataFrame(out)
    df["url_list"] = [" ".join(extract_urls(b)) for b in df.body]
    df["body_text"] = df["body"]
    return df


# ----------------------------------------------------------------------------------------- overlap audit
def overlap_with_development(ext: pd.DataFrame, cache_file: Path, bands: int = 32, thr: float = 0.8) -> pd.DataFrame:
    """Flag external records that duplicate (normalised SHA-256) or near-duplicate (MinHash Jaccard >= thr) any
    development e-mail.  Uses the MinHash signatures of the development pool computed by the audit (same hasher)."""
    import pickle
    c = pickle.load(open(cache_file, "rb"))
    dev_h = set(c["uniq"])
    dev_sigs = np.asarray(c["sigs"], dtype=np.uint64)
    mh = MinHasher(dev_sigs.shape[1], 5)
    r = dev_sigs.shape[1] // bands
    index = [dict() for _ in range(bands)]
    for i, s in enumerate(dev_sigs):
        for b in range(bands):
            index[b].setdefault(s[b * r:(b + 1) * r].tobytes(), []).append(i)
    exact, near, best = [], [], []
    for s_, b_ in zip(ext.subject.fillna(""), ext.body.fillna("")):
        t = normalise(s_, b_)
        h = hashlib.sha256(t.encode("utf-8", "replace")).hexdigest()
        sig = mh.signature(t)
        cand = set()
        for b in range(bands):
            cand.update(index[b].get(sig[b * r:(b + 1) * r].tobytes(), ())[:500])
        j = max((float(np.mean(dev_sigs[k] == sig)) for k in cand), default=0.0)
        exact.append(h in dev_h); best.append(j); near.append(j >= thr)
    ext = ext.copy()
    ext["dup_zenodo_exact"], ext["max_jaccard_zenodo"] = exact, best
    ext["overlap_zenodo"] = np.array(exact) | np.array(near)
    return ext


def internal_duplicates(ext: pd.DataFrame) -> pd.Series:
    """True for every record whose normalised text already appeared earlier in the same external source."""
    h = [hashlib.sha256(normalise(s, b).encode("utf-8", "replace")).hexdigest() for s, b in zip(ext.subject.fillna(""), ext.body.fillna(""))]
    return pd.Series(h, index=ext.index).duplicated(keep="first") if len(h) else pd.Series(dtype=bool)


def build_external(root: Path, cache_file: Path, dest: Path) -> tuple[pd.DataFrame, dict]:
    """Clone, parse, hash and audit both sources; returns the external frame and a manifest."""
    meta = [clone(n, dest) for n in REPOS]
    pp = parse_phishing_pot(Path(meta[0]["path"]))
    pf = parse_phishfuzzer(Path(meta[1]["path"]))
    ext = pd.concat([pp, pf], ignore_index=True)
    ext["dup_within_source"] = False
    for s, g in ext.groupby("source"):
        ext.loc[g.index, "dup_within_source"] = internal_duplicates(g).values
    ext = overlap_with_development(ext, cache_file)
    # an LLM variant inherits the status of its human seed: rewriting a development e-mail does not make it new
    seeds = ext[ext.source == "PhishFuzzer_human"].set_index("group")
    bad_seed = set(seeds.index[seeds.overlap_zenodo | seeds.dup_within_source])
    ext["seed_in_development"] = (ext.source == "PhishFuzzer_LLM") & ext.group.isin(bad_seed)
    ext["usable"] = (~ext.overlap_zenodo & ~ext.dup_within_source & ~ext.seed_in_development
                     & (ext.body.str.strip().str.len() > 0))
    man = {"sources": meta, "counts": {s: {"raw": int(len(g)), "dup_within_source": int(g.dup_within_source.sum()),
                                           "overlap_zenodo": int(g.overlap_zenodo.sum()),
                                           "dup_zenodo_exact": int(g.dup_zenodo_exact.sum()),
                                           "seed_in_development": int(g.seed_in_development.sum()),
                                           "usable": int(g.usable.sum()),
                                           "usable_by_class": {str(k): int(v) for k, v in g[g.usable].semantic_class.value_counts().items()}}
                                       for s, g in ext.groupby("source")},
           "licence": {"PhishingPot": "CC BY-NC 4.0", "PhishFuzzer_human": "CC BY-NC 4.0 (seeds from third-party corpora keep their terms)",
                       "PhishFuzzer_LLM": "CC BY-NC 4.0"}}
    return ext, man
