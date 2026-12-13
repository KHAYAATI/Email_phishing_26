"""Phase C - Dataset Provenance Engine.

Produces:
  data/manifests/dataset_manifest.json
  data/manifests/dataset_inventory.csv
  data/manifests/dataset_integrity_report.csv
  data/manifests/dataset_label_mapping.json
  data/manifests/dataset_provenance_graph.json
and the harmonised table data/processed/emails_harmonised.parquet|.csv.gz
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import P, dump_json, get_logger, sha256_file, sha256_text

# --------------------------------------------------------------------------------------------- schema
CANONICAL = ["subject", "body", "sender", "receiver", "date", "urls", "label"]
SYNONYMS = {
    "subject": ["subject", "email_subject", "title"],
    "body": ["body", "text", "message", "content", "email_text", "email_body", "text_combined", "mail", "email", "features"],
    "sender": ["sender", "from", "from_address", "email_from"],
    "receiver": ["receiver", "to", "recipient", "email_to"],
    "date": ["date", "timestamp", "datetime", "time", "sent_date"],
    "urls": ["urls", "url", "has_url", "url_count", "email_urls_flag"],
    "label": ["label", "class", "is_phishing", "phishing", "spam", "target", "category", "email_type", "label_str"],
    # Kaggle "Phishing_Email.csv" style: "Email Text" / "Email Type"
}
POS_LABELS = {"1", "1.0", "phishing", "phish", "spam", "malicious", "fraud", "phishing email", "phishing_email", "true", "yes", "bad", "scam"}
NEG_LABELS = {"0", "0.0", "ham", "legitimate", "legit", "benign", "safe email", "safe_email", "safe", "false", "no", "good", "normal"}

URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'()]+")
TAG_RE = re.compile(r"(?is)<(script|style).*?>.*?</\1>|<[^>]+>")


def to_numpy_backed(df: pd.DataFrame) -> pd.DataFrame:
    """Convert pyarrow-backed / string-dtype columns to plain NumPy (object / int / float). scikit-learn cannot index
    pyarrow ChunkedArrays ("only integer scalar arrays can be converted to a scalar index")."""
    def _needs(dt):
        return isinstance(dt, pd.ArrowDtype) or getattr(dt, "storage", None) in ("pyarrow", "pyarrow_numpy", "python") \
            or str(dt) in ("string", "str")
    if not any(_needs(dt) for dt in df.dtypes):
        return df                      # nothing to convert: no copy (memory)
    out = df.copy()
    for c in out.columns:
        dt = out[c].dtype
        arrow = isinstance(dt, pd.ArrowDtype) or getattr(dt, "storage", None) in ("pyarrow", "pyarrow_numpy", "python")
        if not arrow and str(dt) not in ("string", "str"):
            continue
        if pd.api.types.is_bool_dtype(dt):
            out[c] = out[c].astype(object)
        elif pd.api.types.is_integer_dtype(dt) and not out[c].isna().any():
            out[c] = out[c].to_numpy(dtype=np.int64)
        elif pd.api.types.is_numeric_dtype(dt):
            out[c] = out[c].to_numpy(dtype=np.float64, na_value=np.nan)
        else:
            out[c] = pd.Series(out[c].to_numpy(dtype=object, na_value=None), index=out.index, dtype=object)
    return out


def read_any(path: Path) -> pd.DataFrame:
    return to_numpy_backed(_read_any(path))


def _read_any(path: Path) -> pd.DataFrame:
    """CSV / TSV / JSON / JSONL / Parquet reader, robust to very long e-mail bodies, embedded newlines and NUL bytes.
    Order: fast C engine -> Python engine (no field-size buffer limit) -> NUL-byte stripping. Never executes content."""
    import csv
    import io
    import sys
    suf = path.suffix.lower()
    if suf in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suf == ".jsonl":
        return pd.read_json(path, lines=True)
    if suf == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    sep = "\t" if suf == ".tsv" else ","
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))   # Windows: sys.maxsize overflows a C long
    last = None
    for enc in ("utf-8", "latin-1"):
        for kw in ({"engine": "c", "low_memory": False}, {"engine": "python"}):
            try:
                df = pd.read_csv(path, sep=sep, encoding=enc, on_bad_lines="warn", **kw)
                if kw["engine"] == "python":
                    print(f"  [read_any] {path.name}: read with the Python engine (C engine failed: {str(last)[:80]})")
                return df
            except UnicodeDecodeError as exc:
                last = exc
                break                      # try next encoding
            except (pd.errors.ParserError, csv.Error, OverflowError) as exc:
                last = exc
                continue                   # try the Python engine
    raw = Path(path).read_bytes().replace(b"\x00", b"")   # last resort: NUL bytes break both parsers
    print(f"  [read_any] {path.name}: NUL bytes removed before parsing ({str(last)[:80]})")
    return pd.read_csv(io.BytesIO(raw), sep=sep, encoding="latin-1", engine="python", on_bad_lines="warn")


def discover_schema(df: pd.DataFrame) -> dict:
    cols = {str(c).lower().strip().replace(" ", "_"): c for c in df.columns}
    mapping = {}
    for canon, syns in SYNONYMS.items():
        for s in syns:
            if s in cols and cols[s] not in mapping.values():
                mapping[canon] = cols[s]
                break
    return mapping


def map_label(values: pd.Series) -> tuple[pd.Series, dict]:
    raw = values.astype(str).str.strip().str.lower()
    mapped = pd.Series(np.nan, index=values.index)
    mapped[raw.isin(POS_LABELS)] = 1
    mapped[raw.isin(NEG_LABELS)] = 0
    observed = raw.value_counts(dropna=False).head(50).to_dict()
    table = {k: (1 if k in POS_LABELS else 0 if k in NEG_LABELS else "INVALID") for k in observed}
    return mapped, {"observed_counts": observed, "mapping": table}


def strip_html(text: str) -> str:
    """Text-only HTML removal (regex). Scripts/styles are dropped, never rendered or executed."""
    return TAG_RE.sub(" ", text)


def extract_urls(text: str) -> list[str]:
    return URL_RE.findall(text or "")


# --------------------------------------------------------------------------------------------- engine
ORIGIN_VALUES = {"human", "llm", "ai", "gpt", "wormgpt", "chatgpt", "human-generated", "llm-generated",
                 "human_generated", "llm_generated", "machine", "generated"}


def registry_items(cfg: dict) -> list[dict]:
    """Enumerate every data file of every registered source with its role and label semantics."""
    items = []
    for src in cfg.get("sources", []):
        d = P(cfg, "raw") / src["kind"] / src["name"]
        files = sorted(p for p in d.rglob("*") if p.suffix.lower() in (".csv", ".tsv", ".jsonl", ".parquet")) if d.exists() else []
        for f in files:
            stem = f.stem
            sem = (src.get("per_file_semantics") or {}).get(stem, src.get("label_semantics", "malicious_mixed"))
            items.append({"name": stem if src["kind"] == "zenodo" else f"{src['name']}",
                          "group": src["name"], "role": src["role"], "semantics": sem, "path": f,
                          "orig_split": f.stem.split("-")[0] if src["kind"] == "huggingface" else "",
                          "columns": src.get("columns") or {}, "strip_prefix": src.get("strip_prefix"),
                          "source_id_column": src.get("source_id_column"),
                          "origin_cols": src.get("origin_column_candidates") or [], "licence": src.get("licence")})
    return items


def _harmonise_one(cfg, it, df, log):
    """Map one raw frame to the canonical schema. Returns (frame or None, inventory record, labelmap)."""
    schema = discover_schema(df)
    schema.update({k: v for k, v in (it.get("columns") or {}).items() if v in df.columns})
    rec = {"dataset": it["name"], "group": it["group"], "role": it["role"], "label_semantics": it["semantics"],
           "licence": it.get("licence"), "file": str(Path(it["path"]).name), "orig_split": it.get("orig_split", ""),
           "sha256": sha256_file(it["path"]), "size_bytes": Path(it["path"]).stat().st_size, "rows_raw": len(df),
           "columns_raw": "|".join(map(str, df.columns)), "schema_mapping": json.dumps(schema)}
    if "body" not in schema:
        rec["status"] = "EXCLUDED: no body/text column (add sources[].columns mapping)"
        return None, rec, {}
    origin = None
    for c in it.get("origin_cols", []):
        hit = [col for col in df.columns if str(col).lower() == c]
        if hit:
            origin = df[hit[0]].astype(str).str.lower(); break
    if "label" in schema:
        raw_lab = df[schema["label"]].astype(str).str.strip().str.lower()
        if set(raw_lab.unique()) <= ORIGIN_VALUES:      # label column encodes human-vs-LLM, not phishing
            origin, y, lm = raw_lab, pd.Series(1.0, index=df.index), {
                "note": "label column encodes authorship (human/LLM); all rows mapped to label 1 = "
                        + it["semantics"] + " per source documentation", "observed_counts": raw_lab.value_counts().to_dict()}
        else:
            y, lm = map_label(df[schema["label"]])
    else:
        rec["status"] = "EXCLUDED: no label column"
        return None, rec, {}
    out = pd.DataFrame({"source": it["name"], "source_group": it["group"], "role": it["role"],
                        "row_id": np.arange(len(df)), "orig_split": it.get("orig_split", "")})
    if it.get("source_id_column") and it["source_id_column"] in df.columns:   # keep original source identifiers
        out["source"] = it["group"] + ":" + df[it["source_id_column"]].astype(str).values
    for c in CANONICAL:
        if c == "label":
            continue
        out[c] = df[schema[c]].astype(str).where(df[schema[c]].notna(), None).values if c in schema else None
    if it.get("strip_prefix"):
        out["body"] = out["body"].fillna("").str.replace(it["strip_prefix"], "", regex=False).str.strip()
    out["label"] = y.values
    out["label_raw"] = df[schema["label"]].astype(str).values
    out["origin"] = origin.values if origin is not None else None
    # explicit semantic rule: label 0 -> legitimate ; label 1 -> the source's documented positive semantics
    out["semantic_class"] = np.where(out["label"] == 0, "legitimate", it["semantics"])
    return out, rec, {"label_column": schema["label"], **lm}


def build(cfg: dict, files=None) -> pd.DataFrame:
    """Harmonise every raw corpus into one table and write all provenance artefacts.
    `files`: None -> registry (configs sources), or a list of (name, path) / item dicts (tests, smoke)."""
    log = get_logger("provenance", cfg)
    man = P(cfg, "manifests")
    if files is None:
        items = registry_items(cfg)
    else:
        items = [f if isinstance(f, dict) else {"name": f[0], "group": f[0], "role": "development",
                                                 "semantics": "malicious_mixed", "path": Path(f[1])} for f in files]
    if not items:
        raise FileNotFoundError("No raw dataset files found. Run phase C (download) or place files in data/raw/<kind>/<name>/.")

    frames, inventory, integrity, labelmaps = [], [], [], {}
    for it in items:
        t0 = time.time()
        df = read_any(Path(it["path"]))
        out, rec, lm = _harmonise_one(cfg, it, df, log)
        if out is None:
            inventory.append(rec); log.error("%s excluded: %s", it["name"], rec["status"]); continue
        name = f"{it['name']}|{Path(it['path']).name}"
        labelmaps[name] = lm
        n_invalid = int(out["label"].isna().sum())
        empty_body = int(out["body"].fillna("").str.strip().eq("").sum())
        miss = {c: float(out[c].isna().mean()) for c in CANONICAL if c != "label"}
        const_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
        integrity.append({"dataset": it["name"], "file": Path(it["path"]).name, "rows": len(out), "invalid_labels": n_invalid,
                          "empty_body": empty_body, "constant_columns": "|".join(map(str, const_cols)),
                          **{f"missing_{k}": round(v, 4) for k, v in miss.items()},
                          "label_missing_rate_pos": _label_dependent_missing(out, 1),
                          "label_missing_rate_neg": _label_dependent_missing(out, 0)})
        out = out[out["label"].notna() & out["body"].fillna("").str.strip().ne("")].copy()
        out["label"] = out["label"].astype(int)
        rec.update({"rows_valid": len(out), "n_pos": int(out.label.sum()), "n_neg": int((1 - out.label).sum()),
                    "single_class": bool(out.label.nunique() < 2), "status": "OK", "seconds": round(time.time() - t0, 2)})
        inventory.append(rec)
        frames.append(out)
        log.info("%s [%s]: %d valid rows (pos=%d, neg=%d)", it["name"], it["role"], rec["rows_valid"], rec["n_pos"], rec["n_neg"])

    data = to_numpy_backed(pd.concat(frames, ignore_index=True))
    data["body"] = data["body"].fillna("").str.slice(0, cfg["preprocessing"]["max_body_chars"])
    data["subject"] = data["subject"].fillna("")
    data["body_text"] = data["body"].map(strip_html) if cfg["preprocessing"]["strip_html"] else data["body"]
    data["url_list"] = data["body"].map(lambda t: " ".join(extract_urls(t)))
    data["sha256_raw"] = [sha256_text(f"{s}\n{b}") for s, b in zip(data["subject"], data["body"])]
    data["uid"] = [f"{s}:{o}:{r}" for s, o, r in zip(data["source"], data["orig_split"], data["row_id"])]

    # artefacts -------------------------------------------------------------------------------------------
    pd.DataFrame(inventory).to_csv(man / "dataset_inventory.csv", index=False)
    pd.DataFrame(integrity).to_csv(man / "dataset_integrity_report.csv", index=False)
    dump_json(labelmaps, man / "dataset_label_mapping.json")
    dump_json(provenance_graph(cfg, inventory), man / "dataset_provenance_graph.json")
    dump_json({"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "n_rows": len(data), "datasets": inventory,
               "notes": ["label mapping must be manually validated in dataset_label_mapping.json",
                         "single-class corpora are flagged and never used alone as binary test sets"]},
              man / "dataset_manifest.json")
    out_path = P(cfg, "processed") / "emails_harmonised.pkl"
    data.to_pickle(out_path)
    log.info("harmonised table: %d rows -> %s", len(data), out_path)
    return data


def _label_dependent_missing(df: pd.DataFrame, cls: int) -> float:
    """Fraction of optional metadata fields missing within one class (label-dependent missingness probe)."""
    sub = df[df["label"] == cls]
    if sub.empty:
        return float("nan")
    cols = [c for c in ("sender", "receiver", "date", "urls") if c in sub]
    return round(float(sub[cols].isna().mean().mean()), 4) if cols else float("nan")


def provenance_graph(cfg: dict, inventory: list[dict]) -> dict:
    nodes, edges, seen = [], [], set()
    for src in cfg.get("sources", []):
        nodes.append({"id": src["name"], "type": "collection", "kind": src["kind"], "url": src.get("url"),
                      "licence": src.get("licence"), "role": src["role"],
                      "independent_test_corpus": src["role"].startswith("external_test")})
    for rec in inventory:
        cid = rec["dataset"]
        if cid in seen:
            continue
        seen.add(cid)
        nodes.append({"id": cid, "type": "corpus", "group": rec.get("group"), "role": rec.get("role"),
                      "label_semantics": rec.get("label_semantics"), "single_class": rec.get("single_class"),
                      "status": rec.get("status")})
        if rec.get("group") and rec.get("group") != cid:
            edges.append({"from": rec["group"], "to": cid, "relation": "contains"})
    for src in cfg.get("sources", []):
        if src["role"] == "derived_mirror":
            edges.append({"from": "zenodo_champa", "to": src["name"],
                          "relation": "derived_mirror (same constituent corpora; verified by contamination audit)"})
        if src["name"] == "kaggle_greco_human_llm":
            edges.append({"from": "zenodo_champa", "to": src["name"],
                          "relation": "partial_reuse (human phishing from Nazario + Nigerian Fraud per Greco et al. 2024)"})
    for child, parents in (cfg["provenance"].get("derived_from") or {}).items():
        for par in parents:
            edges.append({"from": par, "to": child, "relation": "derived_from (documented; verify by overlap audit)"})
    return {"nodes": nodes, "edges": edges}


def load_harmonised(cfg: dict) -> pd.DataFrame:
    return to_numpy_backed(pd.read_pickle(P(cfg, "processed") / "emails_harmonised.pkl"))
