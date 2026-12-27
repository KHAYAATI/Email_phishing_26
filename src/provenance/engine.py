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

import fnmatch
import json
import re
import time
import warnings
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


READ_STATS: dict[str, dict] = {}     # path -> {"skipped_lines": n, "reader": name}; filled by read_any / read_text_label_csv


def read_any(path: Path) -> pd.DataFrame:
    """Read one data file. Lines that the CSV parser drops (``on_bad_lines="warn"``) are COUNTED in READ_STATS, so that
    the caller can refuse a file that lost a material share of its records instead of continuing silently."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = _read_any(path)
    skipped = sum(str(w.message).count("Skipping line") for w in caught if issubclass(w.category, pd.errors.ParserWarning))
    for w in caught:                                    # other warnings are passed on unchanged
        if not issubclass(w.category, pd.errors.ParserWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if skipped:
        print(f"  [read_any] {Path(path).name}: {skipped} line(s) dropped by the CSV parser")
    READ_STATS[str(path)] = {"skipped_lines": int(skipped), "reader": "pandas"}
    return to_numpy_backed(df)


_LABEL_TOKENS = None


def _label_tokens() -> set:
    global _LABEL_TOKENS
    if _LABEL_TOKENS is None:
        _LABEL_TOKENS = {t for t in (POS_LABELS | NEG_LABELS | ORIGIN_VALUES) if " " not in t}
    return _LABEL_TOKENS


def read_text_label_csv(path: Path, extra_tokens=None) -> pd.DataFrame:
    """Robust reader for two-column ``text,label`` files whose text field is NOT reliably quoted.

    The LLM-generated files of the Kaggle human/LLM corpus (Greco et al.) hold one e-mail per record with the label in
    the last field, but the e-mail text contains commas (and sometimes line breaks) that are not always quoted.  A
    standard CSV parser then sees a variable number of fields, treats the leading fields as an index, drops the lines
    whose field count differs and keeps text *fragments* as bodies.  Two strategies are tried and the one that
    recovers more records with a valid label is kept:
      A  ``csv.reader`` (quotes honoured, multi-line quoted fields allowed); the label is the LAST field and the text
         is every preceding field joined with commas;
      B  no quoting at all: a record ends at a physical line that ends with ``,<label token>``.
    Never drops a record silently: READ_STATS[path] holds the number of records without a valid label token."""
    import csv
    import io
    raw = Path(path).read_bytes().replace(b"\x00", b"")
    try:
        txt = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        txt = raw.decode("latin-1")
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    tok = set(_label_tokens())
    csv.field_size_limit(2**31 - 1)
    tok |= {str(t).strip().lower() for t in (extra_tokens or [])}       # optional sources[].files[].label_tokens

    def clean(t: str) -> str:
        t = t.strip()
        if len(t) >= 2 and t[0] == '"' and t[-1] == '"':
            t = t[1:-1].replace('""', '"')
        return t

    def strat_a():
        recs = []
        try:
            rows = list(csv.reader(io.StringIO(txt)))
        except csv.Error:
            return []
        for r in rows[1:]:
            if not r or not any(x.strip() for x in r):
                continue
            recs.append((clean(",".join(r[:-1])) if len(r) > 1 else clean(r[0]), r[-1].strip().lower() if len(r) > 1 else ""))
        return recs

    def strat_b():
        end = re.compile(r",\s*\"?([A-Za-z0-9_.\-]{1,16})\"?\s*$")
        recs, buf = [], []
        for line in txt.split("\n")[1:]:
            m = end.search(line)
            if m and m.group(1).lower() in tok:
                buf.append(line[:m.start()])
                recs.append((clean("\n".join(buf)), m.group(1).lower()))
                buf = []
            else:
                buf.append(line)
        if any(x.strip() for x in buf):
            recs.append((clean("\n".join(buf)), ""))
        return recs

    # keep the strategy that leaves the fewest records without a label, then the one that recovers the most records
    # (ties go to the standard CSV reading)
    best, name, score = [], "none", None
    for nm, fn in (("csv_last_field", strat_a), ("line_last_field", strat_b)):
        recs = fn()
        ok = sum(1 for _, lab in recs if lab in tok)
        sc = (len(recs) - ok if ok else 10**9, -ok)
        if score is None or sc < score:
            best, name, score = recs, nm, sc
    df = pd.DataFrame(best, columns=["text", "label"])
    bad = int((~df["label"].isin(tok)).sum()) if len(df) else 0
    READ_STATS[str(path)] = {"skipped_lines": bad, "reader": f"text_label/{name}"}
    if bad:
        print(f"  [read_text_label_csv] {Path(path).name}: {bad} record(s) without a valid label token")
    return df[df["label"].isin(tok)].reset_index(drop=True) if len(df) else df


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
        rules = src.get("files") or []
        for f in files:
            stem = f.stem
            sem = (src.get("per_file_semantics") or {}).get(stem, src.get("label_semantics", "malicious_mixed"))
            rel = f.relative_to(d).as_posix().lower()
            rule = next((r for r in rules if fnmatch.fnmatch(rel, str(r["pattern"]).lower())), None)
            if rules and rule is None and src.get("require_file_rule", True):
                raise RuntimeError(
                    f"{src['name']}: data file '{rel}' matches no entry of sources[].files in the configuration. The class of "
                    f"every file of this source must be declared explicitly (pattern, label, origin); refusing to guess.")
            items.append({"name": stem if src["kind"] == "zenodo" else f"{src['name']}",
                          "rel_path": rel, "rule": rule or {},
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
    rule = it.get("rule") or {}
    raw_lab = df[schema["label"]].astype(str).str.strip().str.lower() if "label" in schema else None
    if "label" in rule:
        # The class is a property of the FILE (e.g. .../llm-generated/legit.csv): it is taken from the declared rule.
        # The in-file label column is kept in label_raw and cross-tabulated in the label-mapping report, but it is
        # not used, because its meaning differs between files of the same source.
        y = pd.Series(float(int(rule["label"])), index=df.index)
        if rule.get("origin"):
            origin = pd.Series(str(rule["origin"]).lower(), index=df.index)
        lm = {"rule": f"label {int(rule['label'])} and origin {rule.get('origin')} from file rule '{rule.get('pattern')}'",
              "in_file_label_counts": raw_lab.value_counts().head(20).to_dict() if raw_lab is not None else {}}
        rec["label_rule"] = f"file rule '{rule.get('pattern')}' -> label {int(rule['label'])}"
    elif raw_lab is not None:
        if len(raw_lab) and set(raw_lab.unique()) <= ORIGIN_VALUES:
            # The column says WHO wrote the message (human / LLM), not WHETHER it is malicious. Version 2.1 mapped
            # every such row to label 1; that mislabelled legitimate files. The class must now be declared per file.
            rec["status"] = ("ERROR: the label column encodes authorship (human/LLM), not the class; declare the class of "
                             "each file in sources[].files (pattern, label, origin)")
            return None, rec, {}
        y, lm = map_label(df[schema["label"]])
        rec["label_rule"] = "in-file label column"
    else:
        rec["status"] = "EXCLUDED: no label column"
        return None, rec, {}
    out = pd.DataFrame({"source": it["name"], "source_group": it["group"], "role": it["role"],
                        "row_id": np.arange(len(df)), "orig_split": it.get("orig_split", ""),
                        "src_file": it.get("rel_path") or Path(it["path"]).name})
    if it.get("source_id_column") and it["source_id_column"] in df.columns:   # keep original source identifiers
        out["source"] = it["group"] + ":" + df[it["source_id_column"]].astype(str).values
    for c in CANONICAL:
        if c == "label":
            continue
        out[c] = df[schema[c]].astype(str).where(df[schema[c]].notna(), None).values if c in schema else None
    if it.get("strip_prefix"):
        out["body"] = out["body"].fillna("").str.replace(it["strip_prefix"], "", regex=False).str.strip()
    out["label"] = y.values
    out["label_raw"] = df[schema["label"]].astype(str).values if "label" in schema else ""
    out["origin"] = origin.values if origin is not None else None
    # explicit semantic rule: label 0 -> legitimate ; label 1 -> the source's documented positive semantics
    out["semantic_class"] = np.where(out["label"] == 0, "legitimate", it["semantics"])
    return out, rec, {"label_column": schema.get("label"), **lm}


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

    frames, inventory, integrity, labelmaps, problems = [], [], [], {}, []
    prov = cfg.get("provenance", {}) or {}
    max_loss = float(prov.get("max_parse_loss", 0.05))
    allow_loss = set(prov.get("parse_loss_allow") or [])
    for it in items:
        t0 = time.time()
        rule = it.get("rule") or {}
        if rule.get("reader") == "text_label":
            df = read_text_label_csv(Path(it["path"]), rule.get("label_tokens"))
        else:
            df = read_any(Path(it["path"]))
        stats = READ_STATS.get(str(Path(it["path"])), {})
        out, rec, lm = _harmonise_one(cfg, it, df, log)
        rec["rel_path"] = it.get("rel_path", Path(it["path"]).name)
        rec["reader"] = stats.get("reader", "pandas"); rec["skipped_lines"] = int(stats.get("skipped_lines", 0))
        if out is None:
            inventory.append(rec); log.error("%s excluded: %s", it["name"], rec["status"])
            if str(rec.get("status", "")).startswith("ERROR"):
                problems.append(f"{rec['rel_path']}: {rec['status']}")
            continue
        name = f"{it['name']}|{Path(it['path']).name}"
        labelmaps[name] = lm
        n_invalid = int(out["label"].isna().sum())
        empty_body = int(out["body"].fillna("").str.strip().eq("").sum())
        miss = {c: float(out[c].isna().mean()) for c in CANONICAL if c != "label"}
        const_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
        integrity.append({"dataset": it["name"], "file": rec["rel_path"], "reader": rec["reader"],
                          "skipped_lines": rec["skipped_lines"], "rows": len(out), "invalid_labels": n_invalid,
                          "empty_body": empty_body, "constant_columns": "|".join(map(str, const_cols)),
                          **{f"missing_{k}": round(v, 4) for k, v in miss.items()},
                          "label_missing_rate_pos": _label_dependent_missing(out, 1),
                          "label_missing_rate_neg": _label_dependent_missing(out, 0)})
        out = out[out["label"].notna() & out["body"].fillna("").str.strip().ne("")].copy()
        out["label"] = out["label"].astype(int)
        n_records = rec["rows_raw"] + rec["skipped_lines"]
        loss = 1.0 - len(out) / n_records if n_records else 1.0
        rec.update({"rows_valid": len(out), "n_pos": int(out.label.sum()), "n_neg": int((1 - out.label).sum()),
                    "parse_loss": round(loss, 4),
                    "single_class": bool(out.label.nunique() < 2), "status": "OK", "seconds": round(time.time() - t0, 2)})
        integrity[-1]["parse_loss"] = rec["parse_loss"]
        # ---- guards: a file that silently loses records, or holds far fewer than documented, stops the pipeline
        if loss > max_loss and rec["rel_path"] not in allow_loss and Path(it["path"]).name not in allow_loss:
            rec["status"] = (f"ERROR: {loss:.1%} of the records were lost while parsing ({rec['skipped_lines']} dropped lines, "
                             f"{n_invalid} invalid labels, {empty_body} empty bodies; limit {max_loss:.0%})")
        if rule.get("min_rows") and not cfg.get("project", {}).get("smoke") and len(out) < int(rule["min_rows"]):
            rec["status"] = f"ERROR: {len(out)} valid rows, expected at least {int(rule['min_rows'])} (file rule)"
        if str(rec["status"]).startswith("ERROR"):
            problems.append(f"{rec['rel_path']}: {rec['status']}")
        inventory.append(rec)
        frames.append(out)
        log.info("%s [%s]: %d valid rows (pos=%d, neg=%d)", it["name"], it["role"], rec["rows_valid"], rec["n_pos"], rec["n_neg"])

    # the ingestion audit is written BEFORE any failure so that it can be inspected
    for sub_dir, fname, rows in ((man, "dataset_inventory.csv", inventory), (man, "dataset_integrity_report.csv", integrity)):
        pd.DataFrame(rows).to_csv(sub_dir / fname, index=False)
    try:
        cols = ["dataset", "group", "role", "rel_path", "reader", "label_rule", "rows_raw", "skipped_lines", "rows_valid",
                "parse_loss", "n_pos", "n_neg", "status"]
        inv = pd.DataFrame(inventory)
        inv[[c for c in cols if c in inv.columns]].to_csv(P(cfg, "tables") / "ingestion_audit.csv", index=False)
    except Exception as exc:  # noqa: BLE001
        log.warning("ingestion_audit.csv not written: %s", exc)
    if problems:
        raise RuntimeError("Ingestion stopped: " + str(len(problems)) + " file(s) failed the integrity guards "
                           "(see data/manifests/dataset_inventory.csv and results/tables/ingestion_audit.csv):\n  - "
                           + "\n  - ".join(problems)
                           + "\nFix the parser or the file rule; to accept a documented loss, list the file in "
                             "provenance.parse_loss_allow of configs/project.yaml.")
    data = to_numpy_backed(pd.concat(frames, ignore_index=True))
    data["body"] = data["body"].fillna("").str.slice(0, cfg["preprocessing"]["max_body_chars"])
    data["subject"] = data["subject"].fillna("")
    data["body_text"] = data["body"].map(strip_html) if cfg["preprocessing"]["strip_html"] else data["body"]
    data["url_list"] = data["body"].map(lambda t: " ".join(extract_urls(t)))
    data["sha256_raw"] = [sha256_text(f"{s}\n{b}") for s, b in zip(data["subject"], data["body"])]
    # unique message identifier: source, FILE and row. (v2.1 used source:split:row, which repeats when a source has
    # several files with the same split name, e.g. the four Kaggle files or the two Hugging Face test shards.)
    data["uid"] = [f"{s}:{f}:{r}" for s, f, r in zip(data["source"], data["src_file"], data["row_id"])]
    assert data["uid"].is_unique, "uid must identify one message"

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
