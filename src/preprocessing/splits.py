"""Phase D/E - group-aware, leakage-safe evaluation protocols.

Every protocol returns a list of folds: dict(name, train_idx, val_idx, test_idx, meta). Groups are campaign
families from the audit, so a template, a near-duplicate cluster or a normalised duplicate never crosses a split.
The *locked test set* is drawn once with a fixed seed independent of the experiment seeds and is never used for
model selection, feature selection, threshold selection or hyper-parameter tuning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.leakage.audit import assert_split_disjoint
from src.utils import parse_dates


SKIPPED: list[dict] = []   # folds rejected because purging left too few examples of a class (reported, not hidden)


def _enough(df, idx, cfg, name, seed) -> bool:
    k = cfg["splits"].get("min_class_train", 20)
    cnt = np.bincount(df["label"].values[idx].astype(int), minlength=2)
    if cnt.min() < k:
        SKIPPED.append({"fold": name, "seed": seed, "reason": f"after campaign purge the training set has "
                        f"{cnt[0]} legitimate / {cnt[1]} malicious e-mails (< {k})"})
        return False
    return True


def _groups(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    if cfg["splits"]["group_by"] == "campaign" and "campaign_id" in df:
        return df["campaign_id"].values
    return np.arange(len(df))


def binary_sources(df: pd.DataFrame) -> list[str]:
    g = df.groupby("source")["label"].nunique()
    return sorted(g[g == 2].index)


def locked_split(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Assign train/test once. Returns a Series of 'devel' / 'locked_test'."""
    gss = GroupShuffleSplit(1, test_size=cfg["splits"]["test_size"], random_state=cfg["splits"]["locked_test_seed"])
    dev, test = next(gss.split(df, df["label"], _groups(df, cfg)))
    s = pd.Series("devel", index=df.index)
    s.iloc[test] = "locked_test"
    return s


def within_corpus(df: pd.DataFrame, cfg: dict, seed: int) -> dict:
    """Pooled group-aware split: devel -> (train, val) by seed; test = locked."""
    lock = locked_split(df, cfg)
    dev_idx = np.where(lock.values == "devel")[0]
    test_idx = np.where(lock.values == "locked_test")[0]
    g = _groups(df, cfg)[dev_idx]
    gss = GroupShuffleSplit(1, test_size=cfg["splits"]["val_size"] / (1 - cfg["splits"]["test_size"]), random_state=seed)
    tr, va = next(gss.split(dev_idx, groups=g))
    return {"name": "within_pooled", "train_idx": dev_idx[tr], "val_idx": dev_idx[va], "test_idx": test_idx,
            "meta": {"seed": seed}}


def random_split(df: pd.DataFrame, cfg: dict, seed: int) -> dict:
    """NAIVE row-level random split (no grouping, duplicates kept). Used ONLY to quantify leakage inflation (RQ1)."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(df))
    n_te = int(len(df) * cfg["splits"]["test_size"]); n_va = int(len(df) * cfg["splits"]["val_size"])
    return {"name": "naive_random", "train_idx": idx[n_te + n_va:], "val_idx": idx[n_te:n_te + n_va],
            "test_idx": idx[:n_te], "meta": {"seed": seed, "WARNING": "leaky by design (RQ1 only)"}}


PURGE_MODE = "campaign"     # set from cfg["splits"]["purge_mode"] by the protocol builders


def _purge(train_idx: np.ndarray, test_idx: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """Remove from train the rows linked to the test set.
    campaign (default, conservative): same campaign family, near-duplicate cluster or normalised hash.
    direct: same normalised hash or near-duplicate cluster, or a DIRECT MinHash link (Jaccard >= campaign threshold)
            to a test row; avoids single-linkage chaining that can empty whole classes. Report which mode was used."""
    keep = np.ones(len(train_idx), bool)
    keys = ("campaign_id", "near_dup_cluster", "h_norm") if PURGE_MODE == "campaign" else ("near_dup_cluster", "h_norm")
    for key in keys:
        if key in df:
            bad = set(df[key].values[test_idx])
            keep &= ~np.isin(df[key].values[train_idx], list(bad))
    if PURGE_MODE == "direct" and "u_idx" in df and LINKS is not None:
        tu = set(df["u_idx"].values[test_idx])
        a, b = LINKS
        linked = set(b[np.isin(a, list(tu))]) | set(a[np.isin(b, list(tu))])
        keep &= ~np.isin(df["u_idx"].values[train_idx], list(linked))
    return train_idx[keep]


LINKS = None


def configure(cfg: dict) -> None:
    """Read purge mode and the direct MinHash links written by the audit."""
    global PURGE_MODE, LINKS
    from src.utils import P
    PURGE_MODE = cfg["splits"].get("purge_mode", "campaign")
    f = P(cfg, "processed") / "campaign_links.npz"
    if f.exists():
        z = np.load(f)
        LINKS = (z["a"], z["b"])


def _val_from(train_idx: np.ndarray, df: pd.DataFrame, cfg: dict, seed: int):
    g = _groups(df, cfg)[train_idx]
    gss = GroupShuffleSplit(1, test_size=cfg["splits"]["val_size"], random_state=seed)
    tr, va = next(gss.split(train_idx, groups=g))
    return train_idx[tr], train_idx[va]


def leave_one_corpus_out(df: pd.DataFrame, cfg: dict, seed: int) -> list[dict]:
    folds = []
    for held in binary_sources(df):  # only corpora with both classes can be binary test sets
        te = np.where(df["source"].values == held)[0]
        tr = np.where(df["source"].values != held)[0]
        tr = _purge(tr, te, df)
        if not _enough(df, tr, cfg, f"loco::{held}", seed):
            continue
        tr, va = _val_from(tr, df, cfg, seed)
        folds.append({"name": f"loco::{held}", "train_idx": tr, "val_idx": va, "test_idx": te,
                      "meta": {"seed": seed, "held_out": held}})
    return folds


THREAT_PAIRS = {"Nazario": "SpamAssasin", "Nigerian_Fraud": "Enron"}   # default pairing, fixed before any run (R1)


def leave_one_threat_out(df: pd.DataFrame, cfg: dict, seed: int) -> list[dict]:
    """R1 (exploratory, added in revision): leave one THREAT corpus out.

    Standard LOCO can only hold out corpora that contain both classes, and in the development pool these are all
    spam-versus-legitimate corpora; the phishing corpus (Nazario) and the advance-fee-fraud corpus (Nigerian_Fraud)
    are single-class and therefore never tested under corpus shift.  Here each single-class malicious corpus M is
    held out TOGETHER with one binary corpus B, fixed a priori (splits.threat_holdout_pairs):
        test  = all messages of M (positives) + the legitimate messages of B (negatives)
        train = every other corpus, i.e. without M and without B (both classes of B), then purged of campaign /
                near-duplicate / normalised-hash links to the test set.
    Because M is the only source of its threat class, the training set contains NO message of that class: the fold
    measures detection of an unseen threat type on legitimate mail from an unseen corpus."""
    pairs = (cfg.get("splits", {}) or {}).get("threat_holdout_pairs") or THREAT_PAIRS
    src = df["source"].values; y = df["label"].values
    folds = []
    for held, neg in pairs.items():
        pos_idx = np.where((src == held) & (y == 1))[0]
        neg_idx = np.where((src == neg) & (y == 0))[0]
        if len(pos_idx) < 20 or len(neg_idx) < 20:
            SKIPPED.append({"fold": f"loto::{held}", "seed": seed,
                            "reason": f"{len(pos_idx)} malicious in {held} / {len(neg_idx)} legitimate in {neg} (< 20)"})
            continue
        te = np.sort(np.r_[pos_idx, neg_idx])
        tr = np.where((src != held) & (src != neg))[0]
        tr = _purge(tr, te, df)
        if not _enough(df, tr, cfg, f"loto::{held}", seed):
            continue
        tr, va = _val_from(tr, df, cfg, seed)
        folds.append({"name": f"loto::{held}", "train_idx": tr, "val_idx": va, "test_idx": te,
                      "meta": {"seed": seed, "held_out_threat": held, "held_out_legitimate": neg}})
    return folds


def source_to_source(df: pd.DataFrame, cfg: dict, seed: int) -> list[dict]:
    folds, srcs = [], binary_sources(df)
    for a in srcs:
        for b in srcs:
            if a == b:
                continue
            tr = np.where(df["source"].values == a)[0]
            te = np.where(df["source"].values == b)[0]
            tr = _purge(tr, te, df)
            if not _enough(df, tr, cfg, f"s2s::{a}->{b}", seed):
                continue
            tr, va = _val_from(tr, df, cfg, seed)
            folds.append({"name": f"s2s::{a}->{b}", "train_idx": tr, "val_idx": va, "test_idx": te,
                          "meta": {"seed": seed, "train": a, "test": b}})
    return folds


def temporal(df: pd.DataFrame, cfg: dict, seed: int, q: float = 0.8) -> list[dict]:
    """Train on the earliest 80% (by parsed timestamp), test on the latest 20%. Only rows with a parseable date."""
    d = parse_dates(df["date"]) if "date" in df else None          # row-wise parsing: independent of row order
    if d is None or d.notna().sum() < 100:
        return []
    ok = np.where(d.notna().values)[0]
    cut = d.iloc[ok].quantile(q)
    tr = ok[(d.iloc[ok] <= cut).values]; te = ok[(d.iloc[ok] > cut).values]
    tr = _purge(tr, te, df)
    if len(te) == 0 or len(np.unique(df["label"].values[te])) < 2 or not _enough(df, tr, cfg, "temporal", seed):
        return []
    tr, va = _val_from(tr, df, cfg, seed)
    return [{"name": "temporal", "train_idx": tr, "val_idx": va, "test_idx": te,
             "meta": {"seed": seed, "cutoff": str(cut), "caveat": "dates are sender-controlled metadata"}}]


def campaign_holdout(df: pd.DataFrame, cfg: dict, seed: int, frac: float = 0.2) -> list[dict]:
    """Hold out whole campaign families: a random 20 % (seeded) of the families that contain more than one message.
    No further purge is applied: every message of a held-out family is in the test set."""
    if "campaign_id" not in df:
        return []
    sizes = df["campaign_id"].value_counts()
    multi = sizes[sizes > 1]
    if multi.empty:
        return []
    rng = np.random.RandomState(seed)
    chosen = set(rng.choice(multi.index, size=max(1, int(len(multi) * frac)), replace=False))
    te = np.where(df["campaign_id"].isin(chosen).values)[0]
    tr = np.where(~df["campaign_id"].isin(chosen).values)[0]
    if len(np.unique(df["label"].values[te])) < 2 or not _enough(df, tr, cfg, "campaign_holdout", seed):
        return []
    tr, va = _val_from(tr, df, cfg, seed)
    return [{"name": "campaign_holdout", "train_idx": tr, "val_idx": va, "test_idx": te,
             "meta": {"seed": seed, "n_campaigns_held": len(chosen)}}]


def check_fold(df: pd.DataFrame, fold: dict) -> dict:
    """Disjointness assertions recorded with every fold (unit-tested)."""
    s = pd.Series("none", index=df.index)
    s.iloc[fold["train_idx"]] = "train"; s.iloc[fold["val_idx"]] = "val"; s.iloc[fold["test_idx"]] = "test"
    sub = df.assign(split=s)
    sub = sub[sub.split != "none"]
    inter = {
        "train_val": len(np.intersect1d(fold["train_idx"], fold["val_idx"])),
        "train_test": len(np.intersect1d(fold["train_idx"], fold["test_idx"])),
        "val_test": len(np.intersect1d(fold["val_idx"], fold["test_idx"])),
    }
    groups_crossing = assert_split_disjoint(sub[sub.split.isin(["train", "test"])], "split")
    return {"row_overlap": inter, "groups_crossing_train_test": groups_crossing}
