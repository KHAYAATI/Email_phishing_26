"""Phase D - multi-level leakage and data-integrity audit (runs BEFORE any model training).

Level 1  exact duplicates      (raw SHA-256, exact body, exact URL set)
Level 2  normalised duplicates (Unicode NFKC, HTML, whitespace, case, header noise, URL canonicalisation)
Level 3  near duplicates       (MinHash + LSH on character shingles, verified Jaccard; TF-IDF cosine spot-check)
Level 4  campaign families     (union-find over near-duplicate links + shared rare URL domains; label-free)
Level 5  cross-corpus contamination matrix and split-overlap checks
Level 6  artefact leakage      (predictability of dataset identity, formatting, missingness, period)
"""
from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter, defaultdict
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.utils import P, dump_json, get_logger, sha256_text

_MERSENNE = (1 << 61) - 1
_WS = re.compile(r"\s+")
_TAG = re.compile(r"(?is)<(script|style).*?>.*?</\1>|<[^>]+>")
_URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'()]+")
_HDR = re.compile(r"(?im)^(from|to|cc|date|subject|message-id|received|return-path|x-[\w-]+):.*$")
_NUM = re.compile(r"\d+")


# ------------------------------------------------------------------------------------------ normalisation
def canon_url(u: str) -> str:
    u = u if "://" in u else "http://" + u
    try:
        s = urlsplit(u)
    except ValueError:
        return u.lower()
    host = (s.hostname or "").lower().rstrip(".")
    path = _NUM.sub("0", s.path or "/")
    return f"{host}{path}"  # query and fragment dropped: tracking ids create spurious uniqueness


def registered_domain(u: str) -> str:
    """Heuristic eTLD+1 (no external PSL dependency): last two labels, three for common 2nd-level ccTLDs."""
    host = canon_url(u).split("/")[0]
    if re.fullmatch(r"[\d.]+", host):
        return host
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in {"co", "com", "ac", "gov", "org", "net", "edu"} and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def normalise(subject: str, body: str) -> str:
    t = f"{subject}\n{body}"
    t = unicodedata.normalize("NFKC", t)
    t = _TAG.sub(" ", t)
    t = _HDR.sub(" ", t)
    t = _URL.sub(lambda m: " URL_" + canon_url(m.group(0)) + " ", t)
    t = t.lower()
    t = _WS.sub(" ", t).strip()
    return t


# ------------------------------------------------------------------------------------------ MinHash / LSH
class MinHasher:
    """Dependency-free MinHash (same scheme as datasketch): h_i(x) = ((a_i * x + b_i) mod (2^61 - 1)) & (2^32 - 1)
    with a_i, b_i drawn uniformly below 2^61 - 1 and x a 32-bit shingle hash. The 64-bit product wraps by design;
    with 61-bit multipliers each h_i behaves as an independent random permutation.
    (v1.0 used multipliers < 2^31 so the product barely wrapped: the permutations were nearly identical and the
    estimated Jaccard was grossly inflated on real e-mails - fixed in v1.1, see tests.)"""

    VERSION = "minhash-v2"

    def __init__(self, num_perm: int = 128, k: int = 5, seed: int = 1, max_chars: int = 4000):
        g = np.random.default_rng(seed)
        self.a = g.integers(1, _MERSENNE, size=num_perm, dtype=np.uint64)
        self.b = g.integers(0, _MERSENNE, size=num_perm, dtype=np.uint64)
        self.k, self.max_chars, self.num_perm = k, max_chars, num_perm

    def shingles(self, text: str) -> np.ndarray:
        t = text[: self.max_chars]
        if len(t) < self.k:
            t = t.ljust(self.k)
        sh = {zlib.crc32(t[i:i + self.k].encode("utf-8", "replace")) for i in range(len(t) - self.k + 1)}
        return np.fromiter(sh, dtype=np.uint64, count=len(sh))

    def signature(self, text: str) -> np.ndarray:
        x = self.shingles(text)
        with np.errstate(over="ignore"):
            hv = ((self.a[:, None] * x[None, :] + self.b[:, None]) % np.uint64(_MERSENNE)) & np.uint64(0xFFFFFFFF)
        return hv.min(axis=1)


def lsh_links(sigs: np.ndarray, bands: int, threshold: float, max_bucket: int):
    """Memory-safe MinHash-LSH: candidate pairs are verified bucket by bucket (vectorised) and only pairs with
    estimated Jaccard >= threshold are kept, as compact int64 codes + float32 similarities.
    Oversized buckets (large spam/phishing campaigns) are NOT skipped: they are processed in chunks of max_bucket
    plus a star from the bucket's first member, so the campaign stays connected.
    Returns (a, b, sim) arrays with a < b, unique."""
    n, m = sigs.shape
    r = m // bands
    codes, sims, oversized = [], [], 0

    def verify(ids):
        sub = sigs[ids]
        S = (sub[:, None, :] == sub[None, :, :]).mean(axis=2)
        iu, ju = np.triu_indices(len(ids), 1)
        keep = S[iu, ju] >= threshold
        if keep.any():
            a_, b_ = np.asarray(ids)[iu[keep]], np.asarray(ids)[ju[keep]]
            lo, hi = np.minimum(a_, b_), np.maximum(a_, b_)
            codes.append(lo.astype(np.int64) * n + hi); sims.append(S[iu, ju][keep].astype(np.float32))

    for bnd in range(bands):
        buckets = defaultdict(list)
        block = np.ascontiguousarray(sigs[:, bnd * r:(bnd + 1) * r])
        for i in range(n):
            buckets[block[i].tobytes()].append(i)
        for ids in buckets.values():
            if len(ids) < 2:
                continue
            if len(ids) <= max_bucket:
                verify(ids)
            else:
                oversized += 1
                for c in range(0, len(ids), max_bucket):
                    verify(ids[c:c + max_bucket])
                first = ids[0]; rest = np.asarray(ids[1:])
                st = (sigs[rest] == sigs[first]).mean(axis=1)
                keep = st >= threshold
                if keep.any():
                    codes.append(np.minimum(first, rest[keep]).astype(np.int64) * n + np.maximum(first, rest[keep]))
                    sims.append(st[keep].astype(np.float32))
        del buckets
        if len(codes) > 64:   # compact periodically
            c_ = np.concatenate(codes); s_ = np.concatenate(sims)
            u, inv = np.unique(c_, return_inverse=True)
            sm = np.zeros(len(u), np.float32); np.maximum.at(sm, inv, s_)
            codes, sims = [u], [sm]
    if not codes:
        e = np.zeros(0, np.int64)
        return e, e, np.zeros(0, np.float32), oversized
    c_ = np.concatenate(codes); s_ = np.concatenate(sims)
    u, inv = np.unique(c_, return_inverse=True)
    sm = np.zeros(len(u), np.float32); np.maximum.at(sm, inv, s_)
    return u // n, u % n, sm, oversized


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


# ------------------------------------------------------------------------------------------ audit
def run_audit(cfg: dict, data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    from src.provenance.engine import to_numpy_backed
    data = to_numpy_backed(data)
    log = get_logger("leakage", cfg)
    L = cfg["leakage"]
    rep = P(cfg, "reports")
    tab = P(cfg, "tables")
    df = data.reset_index(drop=True)
    del data
    import gc; gc.collect()
    n = len(df)

    # Level 1 ---------------------------------------------------------------------------------------------
    df["h_raw"] = df["sha256_raw"]
    df["h_body"] = [sha256_text(b) for b in df["body"].fillna("")]
    df["url_set"] = [" ".join(sorted({canon_url(u) for u in _URL.findall(b or "")})) for b in df["body"]]
    # Level 2 ---------------------------------------------------------------------------------------------
    # streaming pass (memory-safe for ~200k e-mails): the normalised text is never stored for all rows;
    # only its hash, and for UNIQUE texts the MinHash signature and the registered domains, are kept
    mh = MinHasher(L["minhash_num_perm"], L["shingle_k"])
    import pickle
    cache = P(cfg, "processed") / "minhash_cache.pkl"
    fp = (MinHasher.VERSION, n, L["minhash_num_perm"], L["shingle_k"], sha256_text("".join(df["sha256_raw"].iloc[::997])))
    if cache.exists():
        with open(cache, "rb") as fh:
            c = pickle.load(fh)
        if c.get("fingerprint") == fp:
            h_norm, sig_list, dom_list, first_row = c["h_norm"], c["sigs"], c["doms"], c["first_row"]
            seen = {h: k for k, h in enumerate(c["uniq"])}
            log.info("  MinHash cache re-used (%d unique texts)", len(seen))
    if "seen" not in locals():
        h_norm, sig_list, dom_list, first_row, seen = [], [], [], [], {}
    for i, (s_, b_) in enumerate(zip(df["subject"], df["body"]) if not h_norm else []):
        t = normalise(s_, b_)
        h = sha256_text(t)
        h_norm.append(h)
        if h not in seen:
            seen[h] = len(sig_list)
            sig_list.append(mh.signature(t))
            dom_list.append({registered_domain(u) for u in _URL.findall(t.replace("url_", "http://"))})
            first_row.append(i)
        if i and i % 20000 == 0:
            log.info("  normalised + hashed %d / %d e-mails (%d unique)", i, n, len(sig_list))
    if not cache.exists() or "c" not in locals() or c.get("fingerprint") != fp:
        with open(cache, "wb") as fh:
            pickle.dump({"fingerprint": fp, "h_norm": h_norm, "sigs": np.vstack(sig_list) if len(sig_list) else sig_list,
                         "doms": dom_list, "first_row": first_row, "uniq": list(seen.keys())}, fh)
    df["h_norm"] = h_norm

    def dup_stats(col: str) -> dict:
        vc = df.loc[df[col].astype(str).str.len() > 0, col].value_counts()
        dup_groups = vc[vc > 1]
        rows_in = int(dup_groups.sum())
        conflict = df[df[col].isin(dup_groups.index)].groupby(col)["label"].nunique()
        return {"groups": int(len(dup_groups)), "rows_in_groups": rows_in,
                "redundant_rows": int(rows_in - len(dup_groups)),
                "label_conflict_groups": int((conflict > 1).sum())}

    level = {"L1_exact_raw": dup_stats("h_raw"), "L1_exact_body": dup_stats("h_body"),
             "L1_exact_urlset": dup_stats("url_set") if df["url_set"].str.len().gt(0).any() else {},
             "L2_normalised": dup_stats("h_norm")}
    log.info("L1/L2: %s", level)

    # Level 3: MinHash on unique normalised texts ----------------------------------------------------------
    uniq = pd.DataFrame({"h_norm": list(seen.keys()), "row": first_row})
    sigs = (sig_list if isinstance(sig_list, np.ndarray) else np.vstack(sig_list)) if len(sig_list) else np.zeros((0, 1), dtype=np.uint64)
    del sig_list
    la, lb, lsim, skipped = lsh_links(sigs, L["minhash_bands"], L["campaign_jaccard"], L["max_bucket"])
    near_m = lsim >= L["near_dup_jaccard"]
    log.info("L3: %d verified links (Jaccard >= %.2f), %d near-duplicate pairs (>= %.2f), %d oversized buckets chunked",
             len(la), L["campaign_jaccard"], int(near_m.sum()), L["near_dup_jaccard"], skipped)

    # map unique-text index -> rows
    idx_of = {h: i for i, h in enumerate(uniq["h_norm"])}
    df["u_idx"] = df["h_norm"].map(idx_of)

    # Level 4: campaign families (label-free) --------------------------------------------------------------
    uf_near = UnionFind(len(uniq))
    for a, b in zip(la[near_m], lb[near_m]):
        uf_near.union(int(a), int(b))
    uf = UnionFind(len(uniq))
    for a, b in zip(la, lb):
        uf.union(int(a), int(b))
    # rare shared registered domains (excluding the most frequent 1% of domains, e.g. webmail providers)
    doms = dom_list
    dc = Counter(d for s in doms for d in s)
    common = {d for d, _ in dc.most_common(max(1, len(dc) // 100))}
    first = {}
    for i, s in enumerate(doms):
        for d in s:
            if d in common or dc[d] < 2 or dc[d] > L.get("campaign_domain_max_support", 50):
                continue
            if d in first:
                uf.union(first[d], i)
            else:
                first[d] = i
    # direct (non-transitive) links are kept for the external-test purge: single-linkage campaign components can
    # chain unrelated messages, so external rows are purged only on DIRECT evidence (see src/leakage/policy.py)
    if len(la):
        np.savez_compressed(P(cfg, "processed") / "campaign_links.npz", a=la, b=lb, sim=lsim)
    df["near_dup_cluster"] = [uf_near.find(i) for i in df["u_idx"]]
    df["campaign_id"] = [uf.find(i) for i in df["u_idx"]]
    csize = df["campaign_id"].value_counts()
    level["L3_near_duplicates"] = {"verified_links_campaign_threshold": int(len(la)), "near_dup_pairs": int(near_m.sum()),
                                   "oversized_buckets_chunked": skipped,
                                   "rows_in_near_dup_clusters": int(df["near_dup_cluster"].map(
                                       df["near_dup_cluster"].value_counts()).gt(1).sum())}
    level["L4_campaigns"] = {"n_campaign_ids": int(len(csize)), "multi_email_campaigns": int((csize > 1).sum()),
                             "largest_campaign": int(csize.max()),
                             "campaigns_spanning_sources": int((df.groupby("campaign_id")["source"].nunique() > 1).sum()),
                             "campaigns_with_mixed_labels": int((df.groupby("campaign_id")["label"].nunique() > 1).sum())}

    # TF-IDF cosine spot-check of near-dup pairs (independent second opinion on a sample)
    if near_m.any():
        samp = list(zip(la[near_m][:2000].tolist(), lb[near_m][:2000].tolist()))
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        ids = sorted({i for p in samp for i in p})
        pos = {u: k for k, u in enumerate(ids)}
        texts = [normalise(df["subject"].iat[uniq["row"].iat[u]], df["body"].iat[uniq["row"].iat[u]]) for u in ids]
        X = vec.fit_transform(texts)
        a_idx = np.array([pos[p[0]] for p in samp]); b_idx = np.array([pos[p[1]] for p in samp])
        cos = np.asarray(X[a_idx].multiply(X[b_idx]).sum(axis=1)).ravel()
        level["L3_near_duplicates"]["tfidf_char_cosine_mean"] = float(cos.mean())
        level["L3_near_duplicates"]["tfidf_cosine_agreement"] = float((cos >= L["tfidf_cosine_check"]).mean())

    # Level 5: cross-corpus contamination ----------------------------------------------------------------
    sources = sorted(df["source"].unique())
    mat = pd.DataFrame(0, index=sources, columns=sources, dtype=int)
    for key in ("h_norm", "near_dup_cluster"):
        grp = df.groupby(key)["source"].agg(lambda s: set(s))
        multi = grp[grp.map(len) > 1]
        for srcs in multi:
            for a in srcs:
                for b in srcs:
                    if a != b:
                        mat.loc[a, b] += 1
    mat.to_csv(tab / "leakage_cross_corpus_contamination.csv")

    # Level 6: artefact probes ------------------------------------------------------------------------------
    # artefact probes and SLCI describe the TRAINING benchmark: computed on the development pool only
    dev = df[df["role"] == "development"] if "role" in df else df
    level["L6_artifacts"] = artifact_probes(cfg, dev.reset_index(drop=True))

    pd.DataFrame([{"level": k, **v} for k, v in level.items() if isinstance(v, dict) and k != "L6_artifacts"]) \
        .to_csv(tab / "leakage_duplicate_audit.csv", index=False)
    pd.DataFrame(level["L6_artifacts"]["probes"]).to_csv(tab / "leakage_artifact_probes.csv", index=False)
    dump_json(level, rep / "leakage_report.json")
    log.info("leakage audit written to %s", rep / "leakage_report.json")
    return df, level


def _format_features(df: pd.DataFrame) -> np.ndarray:
    b = df["body"].fillna("")
    s = df["subject"].fillna("")
    feats = np.column_stack([
        np.log1p(b.str.len()), np.log1p(s.str.len()),
        b.str.count(r"<[^>]+>") / (b.str.len() + 1), s.str.count(r"[A-Z]") / (s.str.len() + 1),
        b.str.count(r"\n") / (b.str.len() + 1), b.str.count(r"  ") / (b.str.len() + 1),
        b.str.count(r"[^\x00-\x7f]") / (b.str.len() + 1), b.str.contains("--").astype(float),
    ] + [df[c].isna().astype(float) if c in df else np.ones(len(df)) for c in ("sender", "receiver", "date", "urls")])
    return np.nan_to_num(feats)


def artifact_probes(cfg: dict, df: pd.DataFrame) -> dict:
    """How much non-phishing information (dataset identity, formatting, missingness, period) is learnable?"""
    rng = np.random.RandomState(0)
    cap = cfg["leakage"]["artifact_probe_max_per_source"]
    keep = np.concatenate([g.sample(min(len(g), cap), random_state=0).index.values for _, g in df.groupby("source")])
    sub = df.loc[keep]
    probes = []
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    y_src = np.asarray(sub["source"].astype(str).to_numpy(dtype=object))
    if len(np.unique(y_src)) > 1:
        # (a) dataset identity from text
        X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True) \
            .fit_transform(sub["subject"] + " " + sub["body_text"])
        pred = cross_val_predict(LogisticRegression(max_iter=2000, C=4.0), X, y_src, cv=skf)
        probes.append({"probe": "source_from_text", "balanced_accuracy": balanced_accuracy_score(y_src, pred),
                       "macro_f1": f1_score(y_src, pred, average="macro"),
                       "chance": 1 / len(np.unique(y_src))})
        # (b) dataset identity from formatting + missingness only (no words)
        F = _format_features(sub)
        pred = cross_val_predict(LogisticRegression(max_iter=3000), F, y_src, cv=skf)
        probes.append({"probe": "source_from_format_and_missingness", "balanced_accuracy":
                       balanced_accuracy_score(y_src, pred), "macro_f1": f1_score(y_src, pred, average="macro"),
                       "chance": 1 / len(np.unique(y_src))})
    # (c) label from missingness mask only
    M = np.column_stack([df[c].isna().astype(float) if c in df else np.ones(len(df)) for c in ("sender", "receiver", "date", "urls")])
    if df["label"].nunique() == 2 and M.std(axis=0).sum() > 0:
        yl = df["label"].to_numpy(dtype=np.int64)
        p = cross_val_predict(LogisticRegression(max_iter=1000), M, yl, cv=skf, method="predict_proba")[:, 1]
        probes.append({"probe": "label_from_missingness_only", "roc_auc": roc_auc_score(yl, p), "chance": 0.5})
    # (d) label from source identity only -> source-label confound index
    slci = source_label_confound(df)
    probes.append({"probe": "label_from_source_only", **slci})
    # (e) collection period from text (if dates parse)
    years = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.year if "date" in df else pd.Series(dtype=float)
    ok = years.notna()
    if ok.sum() > 200 and years[ok].nunique() > 1:
        bins = np.asarray(pd.qcut(years[ok], q=min(4, years[ok].nunique()), duplicates="drop").astype(str).to_numpy(dtype=object))
        X = TfidfVectorizer(min_df=2, max_features=30000).fit_transform((df.loc[ok, "subject"] + " " + df.loc[ok, "body_text"]))
        pred = cross_val_predict(LogisticRegression(max_iter=2000), X, bins, cv=StratifiedKFold(3, shuffle=True, random_state=0))
        probes.append({"probe": "period_from_text", "balanced_accuracy": balanced_accuracy_score(bins, pred),
                       "chance": 1 / len(np.unique(bins))})
    _ = rng
    return {"probes": probes, "source_label_confound": slci}


def source_label_confound(df: pd.DataFrame) -> dict:
    """SLCI = I(Y;S)/H(Y): share of label entropy explained by the corpus identity alone (0 = none, 1 = total)."""
    ct = pd.crosstab(df["source"], df["label"]).values.astype(float)
    pj = ct / ct.sum()
    py = pj.sum(0); ps = pj.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(pj * np.log2(pj / (ps[:, None] * py[None, :])))
        hy = -np.nansum(py * np.log2(py))
    single = df.groupby("source")["label"].nunique().eq(1)
    return {"SLCI": float(mi / hy) if hy > 0 else float("nan"), "mutual_information_bits": float(mi),
            "label_entropy_bits": float(hy), "single_class_sources": list(single[single].index)}


def assert_split_disjoint(df: pd.DataFrame, split_col: str = "split") -> dict:
    """Level 5 split checks: no normalised duplicate, near-duplicate cluster or campaign crosses splits."""
    out = {}
    for key in ("h_norm", "near_dup_cluster", "campaign_id"):
        if key not in df:
            continue
        crossing = df.groupby(key)[split_col].nunique()
        out[key] = int((crossing > 1).sum())
    return out
