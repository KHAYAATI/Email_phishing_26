"""Phase D (second half) - apply the audit: role policy, deduplication, external-test purging, usable counts.

Order of operations (each step is counted per source in results/tables/usable_counts_waterfall.csv):
  1 valid             rows with a mapped label and non-empty body (from the provenance engine)
  2 label_conflict    normalised-text groups carrying both labels are removed everywhere
  3 mirror_excluded   rows of derived/mirrored sources are removed (they stay in the contamination matrix)
  4 dev_dedup         within the development pool one representative per normalised-hash group is kept
  5 external_purge    external-test rows linked to the development pool (same normalised hash, near-duplicate
                      cluster or campaign family) are removed; then each external set is deduplicated internally
  6 usable            final count per source, per role and per task (phishing_strict / malicious_any)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import P, dump_json, get_logger


def task_view(df: pd.DataFrame, cfg: dict, task: str | None = None) -> pd.DataFrame:
    task = task or cfg["project"].get("task", "malicious_any")
    allowed = set(cfg["audit_policy"]["tasks"][task]) | {"legitimate"}
    if "semantic_class" not in df:
        return df
    return df[df["semantic_class"].isin(allowed)].reset_index(drop=True)


def _direct_links(cfg, df, dev_live) -> pd.Series:
    """True for rows with a DIRECT campaign link to a development row: MinHash Jaccard >= campaign threshold with
    a development message, or a shared rare registered domain (support <= campaign_domain_max_support)."""
    from src.graphs.pgi import email_domains
    out = pd.Series(False, index=df.index)
    f = P(cfg, "processed") / "campaign_links.npz"
    dev_u = set(dev_live["u_idx"]) if "u_idx" in df else set()
    if f.exists() and dev_u:
        z = np.load(f)
        a, b = z["a"], z["b"]
        linked_u = set(b[np.isin(a, list(dev_u))]) | set(a[np.isin(b, list(dev_u))])
        out |= df["u_idx"].isin(linked_u)
    doms = pd.Series(email_domains(df), index=df.index)
    from collections import Counter
    cnt = Counter(d for s in doms for d in s)
    cap = cfg["leakage"].get("campaign_domain_max_support", 50)
    rare = lambda s: {d for d in s if 2 <= cnt[d] <= cap}  # noqa: E731
    dev_dom = set().union(*[rare(s) for s in doms.loc[dev_live.index]]) if len(dev_live) else set()
    out |= doms.map(lambda s: bool(rare(s) & dev_dom))
    return out


def apply_policy(cfg: dict, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    log = get_logger("policy", cfg)
    pol = cfg.get("audit_policy", {})
    if "role" not in df:
        df["role"] = "development"
    if "source_group" not in df:
        df["source_group"] = df["source"]
    df["excluded_reason"] = ""
    counts = {"valid": df.groupby("source").size()}

    # 2 label conflicts --------------------------------------------------------------------------------------
    if pol.get("drop_label_conflict_groups", True):
        conf = df.groupby("h_norm")["label"].nunique()
        bad = df["h_norm"].isin(conf[conf > 1].index)
        df.loc[bad, "excluded_reason"] = "label_conflict"
    counts["after_label_conflict"] = df[df.excluded_reason == ""].groupby("source").size()

    # 3 mirrors -----------------------------------------------------------------------------------------------
    df.loc[(df.role == "derived_mirror") & (df.excluded_reason == ""), "excluded_reason"] = "derived_mirror"
    counts["after_mirror_exclusion"] = df[df.excluded_reason == ""].groupby("source").size()

    # 4 development dedup -----------------------------------------------------------------------------------
    live = df.excluded_reason == ""
    dev = live & (df.role == "development")
    if pol.get("drop_exact_duplicates_in_development", True):
        sub = df[dev]
        # keep the copy that sits in the ORIGINAL corpus: derived variants (provenance.derived_from children, e.g.
        # Nazario_5 / Nigerian_5) lose their duplicates, not the parents (order-independent, documented choice)
        children = set((cfg.get("provenance", {}).get("derived_from") or {}).keys())
        prio = sub["source"].isin(children).astype(int)
        keep_idx = sub.assign(_p=prio.values).sort_values("_p", kind="stable").drop_duplicates("h_norm", keep="first").index
        drop = sub.index.difference(keep_idx)
        df.loc[drop, "excluded_reason"] = "dev_duplicate"
    counts["after_dev_dedup"] = df[df.excluded_reason == ""].groupby("source").size()

    # 5 external purge + internal dedup ---------------------------------------------------------------------
    dev_live = df[(df.excluded_reason == "") & (df.role == "development")]
    ext = (df.excluded_reason == "") & df.role.str.startswith("external_test")
    for key in pol.get("purge_external_overlap", ["h_norm", "near_dup_cluster", "direct_link"]):
        if key == "direct_link":
            linked = ext & _direct_links(cfg, df, dev_live)
        elif key in df:
            linked = ext & df[key].isin(set(dev_live[key]))
        else:
            continue
        df.loc[linked & (df.excluded_reason == ""), "excluded_reason"] = f"external_overlap_{key}"
    for g, sub in df[(df.excluded_reason == "") & df.role.str.startswith("external_test")].groupby("source_group"):
        drop = sub.index.difference(sub.drop_duplicates("h_norm", keep="first").index)
        df.loc[drop, "excluded_reason"] = "external_internal_duplicate"
    counts["usable"] = df[df.excluded_reason == ""].groupby("source").size()

    # waterfall ---------------------------------------------------------------------------------------------
    meta = df.groupby("source").agg(source_group=("source_group", "first"), role=("role", "first"),
                                    label_semantics=("semantic_class", lambda s: "|".join(sorted(set(s) - {"legitimate"})) or "legitimate"))
    wf = meta.join(pd.DataFrame(counts)).fillna(0)
    fin = df[df.excluded_reason == ""]
    wf["usable_pos"] = fin.groupby("source")["label"].sum()
    wf["usable_neg"] = fin.groupby("source")["label"].apply(lambda s: int((s == 0).sum()))
    for task in cfg["audit_policy"]["tasks"]:
        wf[f"usable_{task}"] = task_view(fin, cfg, task).groupby("source").size()
    wf = wf.fillna(0).reset_index()
    for c in wf.columns:
        if c not in ("source", "source_group", "role", "label_semantics"):
            wf[c] = wf[c].astype(int)
    wf.to_csv(P(cfg, "tables") / "usable_counts_waterfall.csv", index=False)
    reasons = df["excluded_reason"].replace("", "kept").value_counts().to_dict()
    summary = {"by_role": fin.groupby("role").size().to_dict(),
               "by_role_task": {t: task_view(fin, cfg, t).groupby("role").size().to_dict() for t in cfg["audit_policy"]["tasks"]},
               "exclusion_reasons": reasons, "total_usable": int(len(fin)), "total_valid": int(len(df))}
    dump_json(summary, P(cfg, "reports") / "usable_counts_summary.json")

    # group-level contamination (collections, before any exclusion) ------------------------------------------
    groups = sorted(df.source_group.unique())
    M = pd.DataFrame(0, index=groups, columns=groups, dtype=int)
    for key in ("h_norm", "near_dup_cluster"):
        g = df.groupby(key)["source_group"].agg(lambda s: set(s))
        for srcs in g[g.map(len) > 1]:
            for a in srcs:
                for b in srcs:
                    if a != b:
                        M.loc[a, b] += 1
    M.to_csv(P(cfg, "tables") / "leakage_cross_collection_contamination.csv")
    rows_linked = {}
    for a in groups:  # share of rows of collection a linked to collection b
        for b in groups:
            if a == b:
                continue
            A = df[df.source_group == a]; Bset = set(df.loc[df.source_group == b, "near_dup_cluster"])
            rows_linked[(a, b)] = float(A["near_dup_cluster"].isin(Bset).mean()) if len(A) else 0.0
    R = (pd.Series(rows_linked).unstack() if rows_linked else pd.DataFrame()).reindex(index=groups, columns=groups)
    R.to_csv(P(cfg, "tables") / "leakage_cross_collection_row_share.csv")
    log.info("usable e-mails: %s | exclusions: %s", summary["by_role"], reasons)
    df.to_pickle(P(cfg, "processed") / "emails_audit_full.pkl")
    return fin.reset_index(drop=True), wf
