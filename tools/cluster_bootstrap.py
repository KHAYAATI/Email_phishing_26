"""Paired bootstrap that resamples whole campaign families instead of single messages (no training).

    python tools/cluster_bootstrap.py --pred predictions_r1 --proc data/processed --out results_r1/tables/posthoc [--B 2000]
    python tools/cluster_bootstrap.py --figure results_r1/figures/fig_forest_campaign.png --out results_r1/tables/posthoc
Reads the stored per-message predictions (.pkl or .csv.gz) and a message -> cluster map built from the audited data
(or a ready file with --map). For every comparison it reports the message-level interval and the cluster-level one.
Output: campaign_bootstrap.csv. analysis = F1 (difference in F1), F1_value (F1 itself), H1, H3 (difference in FPR).
With --figure the file is only read, and the forest plot of the F1 differences is drawn.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COMP = ["logreg", "linsvm", "tfidf_word", "gbm", "transformer", "PACEX2_ID", "mnb"]
LINEAR = ["logreg", "linsvm", "tfidf_word"]


def cluster_map(proc: Path) -> pd.Series:
    """uid -> cluster. Audited pool: campaign family. GitHub and Apache sources: seed message or thread."""
    a = pd.read_pickle(proc / "emails_audited.pkl")
    m = pd.Series("c:" + a["campaign_id"].astype(str).values, index=a["uid"].astype(str).values)
    del a
    e = pd.read_pickle(proc / "external_all.pkl")[["uid", "source", "group"]]
    e = e[~e.uid.astype(str).isin(m.index)]
    g = pd.Series(("g:" + e.source.astype(str) + ":" + e.group.astype(str)).values, index=e.uid.astype(str).values)
    out = pd.concat([m, g])
    return out[~out.index.duplicated()]


def load(pred, protocol, fold, model, seed):
    for d in pred:
        for ext in (".pkl", ".csv.gz"):
            f = Path(d) / protocol / f"{fold}__{model}__s{seed}{ext}"
            if f.exists():
                return pd.read_pickle(f) if ext == ".pkl" else pd.read_csv(f, low_memory=False)
    return None


def _count(code, k, *cols):
    return np.column_stack([np.bincount(code, weights=c, minlength=k) for c in cols])


def f1(c):       # columns tp, fp, fn
    return 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1e-12)


def paired(parts, stat, B, seed):
    """parts: list of (count matrix per cluster for A, for B). Clusters are resampled inside each part and the
    statistic is averaged over the parts (LOCO: mean over folds)."""
    rng = np.random.default_rng(seed)
    point = np.mean([stat(a.sum(0)) - stat(b.sum(0)) for a, b in parts])
    d = np.zeros(B)
    for a, b in parts:
        k, ab = len(a), np.hstack([a, b]); q = a.shape[1]
        for i in range(B):
            s = np.bincount(rng.integers(0, k, k), minlength=k) @ ab
            d[i] += (stat(s[:q]) - stat(s[q:])) / len(parts)
    return point, d


def compare(frames, stat, prep, cmap, B, seed=0, levels=("message", "cluster")):
    out, info = {}, []
    for level in levels:
        parts = []
        for A, Bf in frames:
            if len(A) != len(Bf) or not (A.y.values == Bf.y.values).all():
                raise ValueError("predictions are not aligned")
            keep, a, b = prep(A, Bf)
            if level == "message":
                code, k = np.arange(keep.sum()), int(keep.sum())
            else:
                cl = cmap.reindex(A.uid.astype(str).values[keep])
                if cl.isna().any():
                    raise ValueError(f"{int(cl.isna().sum())} messages without a cluster")
                code, u = pd.factorize(cl.values); k = len(u); info.append((int(keep.sum()), k, int(np.bincount(code).max())))
            parts.append((_count(code, k, *[x[keep] for x in a]), _count(code, k, *[x[keep] for x in b])))
        p, d = paired(parts, stat, B, seed)
        lo, hi = np.percentile(d, [2.5, 97.5])
        out.update({"delta": p, f"{level}_lo": lo, f"{level}_hi": hi, f"{level}_sd": d.std(ddof=1), f"{level}_share_le0": float((d <= 0).mean()),
                    f"{level}_share_ge0": float((d >= 0).mean())})
    out.update({"messages": sum(i[0] for i in info), "clusters": sum(i[1] for i in info), "largest_cluster": max(i[2] for i in info),
                "design_effect": (out["cluster_sd"] / out["message_sd"]) ** 2 if out.get("message_sd", 0) > 0 else np.nan})
    return out


def f1_interval(A, cmap, B, seed=0):
    """Campaign-level interval of the F1 of one model (mean over the folds)."""
    rng = np.random.default_rng(seed); v = np.zeros(B); point = []
    for a in A:
        code, u = pd.factorize(cmap.reindex(a.uid.astype(str).values).values)
        c = _count(code, len(u), *prep_f1(a, a)[1]); point.append(f1(c.sum(0)))
        for i in range(B):
            v[i] += f1(np.bincount(rng.integers(0, len(c), len(c)), minlength=len(c)) @ c) / len(A)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return {"delta": float(np.mean(point)), "cluster_lo": lo, "cluster_hi": hi, "messages": sum(map(len, A))}


def figure(csv: Path, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False})
    t = pd.read_csv(csv); t = t[t.analysis == "F1"]
    comp = [("transformer", "DistilBERT", "#1f5fa8", "o"), ("mnb", "Multinomial NB", "#6f6f6f", "s"),
            ("logreg", "Logistic regression", "#a87708", "^"), ("linsvm", "Linear SVM", "#6a3d9a", "D")]
    sets = [("loco", 3407, "LOCO (mean of 7)"), ("temporal", 3407, "Temporal"), ("campaign_holdout", 3407, "Campaign hold-out"),
            ("fused", 3407, "FUSED modern, seed 3407"), ("fused", 777, "FUSED modern, seed 777"), ("fused", 1234, "FUSED modern, seed 1234")]
    fig, ax = plt.subplots(figsize=(6.3, 3.9)); ticks = []
    for i, (proto, s, _) in enumerate(sets):
        for j, (c, name, col, mk) in enumerate(comp):
            r = t[(t.protocol == proto) & (t.seed == s) & (t.comparator == c)].iloc[0]; y = -(i * 5.4 + j)
            ax.plot([r.cluster_lo, r.cluster_hi], [y, y], color=col, lw=1.0, solid_capstyle="butt")
            ax.plot([r.message_lo, r.message_hi], [y, y], color=col, lw=3.2, alpha=.45, solid_capstyle="butt")
            ax.plot(r.delta, y, mk, color=col, ms=4, label=name if i == 0 else None)
        ticks.append(-(i * 5.4 + 1.5))
        if i:
            ax.axhline(-(i * 5.4 - 1.2), color="#e3e3e3", lw=.6, zorder=0)
    ax.axvline(0, color="#444444", lw=.8, ls="--"); ax.set_yticks(ticks); ax.set_yticklabels([x[2] for x in sets]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("F1 of PACE-X v2.1 minus F1 of comparator   (right of 0: PACE-X v2.1 is better)"); ax.margins(y=.02)
    ax.legend(loc="lower center", bbox_to_anchor=(.42, 1.0), ncol=4, handletextpad=.3, columnspacing=1.4)
    path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path); plt.close(fig)


def prep_f1(A, B):
    y = A.y.values
    c = lambda d: [((d.p.values >= .5) & (y == 1)).astype(float), ((d.p.values >= .5) & (y == 0)).astype(float), ((d.p.values < .5) & (y == 1)).astype(float)]  # noqa: E731
    return np.ones(len(y), bool), c(A), c(B)


def prep_fpr(A, B):
    y = A.y.values
    c = lambda d: [(d.p.values >= .5).astype(float), np.ones(len(y))]  # noqa: E731
    return y == 0, c(A), c(B)


def fpr(c):
    return c[..., 0] / np.maximum(c[..., 1], 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions_r1"); ap.add_argument("--proc", default="data/processed"); ap.add_argument("--map", default="")
    ap.add_argument("--out", default="results_r1/tables/posthoc"); ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seeds", default="3407,777,1234"); ap.add_argument("--single_seed", type=int, default=3407)
    ap.add_argument("--figure", default="")
    a = ap.parse_args()
    if a.figure:
        figure(Path(a.out) / "campaign_bootstrap.csv", Path(a.figure)); return
    pred = a.pred.split(","); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.map:
        t = pd.read_csv(a.map, dtype=str); cmap = pd.Series(t.cluster.values, index=t.uid.values)
    else:
        cmap = cluster_map(Path(a.proc)); cmap.rename_axis("uid").rename("cluster").reset_index().to_csv(out / "message_clusters.csv.gz", index=False)
    seeds = [int(s) for s in a.seeds.split(",")]; s1 = a.single_seed
    loco = sorted({f.name.split("__PACEX2__")[0] for d in pred for f in Path(d, "loco").glob(f"*__PACEX2__s{s1}.*") if "meta" not in f.name})
    rows = []
    jobs = [("loco", s1, loco), ("temporal", s1, ["temporal"]), ("campaign_holdout", s1, ["campaign_holdout"])] + \
           [("within", s, ["within_pooled"]) for s in seeds] + [("fused", s, ["modern_all"]) for s in seeds]
    for proto, s, folds in jobs:
        A = [load(pred, proto, f, "PACEX2", s) for f in folds]
        if all(x is not None for x in A):
            rows.append({"analysis": "F1_value", "protocol": proto, "seed": s, "model": "PACEX2", "comparator": "", **f1_interval(A, cmap, a.B)})
        for m in COMP:
            B = [load(pred, proto, f, m, s) for f in folds]
            if any(x is None for x in A + B):
                print("missing", proto, s, m); continue
            rows.append({"analysis": "F1", "protocol": proto, "seed": s, "model": "PACEX2", "comparator": m, **compare(list(zip(A, B)), f1, prep_f1, cmap, a.B)})
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    for s in seeds:                                   # H1: PACE-X v2.1-ID against the best other model of each seed
        base = {m: load(pred, "within", "within_pooled", m, s) for m in ["mnb", "logreg", "linsvm", "tfidf_word", "gbm", "rf", "mlp", "emb_lr", "transformer"]}
        base = {m: d for m, d in base.items() if d is not None}
        if not base or load(pred, "within", "within_pooled", "PACEX2_ID", s) is None:
            print("missing within", s); base = {}
        if base:
            best = max(base, key=lambda m: f1(np.array([c.sum() for c in prep_f1(base[m], base[m])[1]])))
            rows.append({"analysis": "H1", "protocol": "within", "seed": s, "model": "PACEX2_ID", "comparator": best,
                         **compare([(load(pred, "within", "within_pooled", "PACEX2_ID", s), base[best])], f1, prep_f1, cmap, a.B)})
        for fold in ("modern_all", "modern_excl_spaphish"):      # H3: false-positive rate on modern legitimate mail
            A = load(pred, "fused", fold, "PACEX2", s)
            for m in LINEAR + ["transformer"]:
                if A is None or load(pred, "fused", fold, m, s) is None:
                    print("missing", fold, s, m); continue
                rows.append({"analysis": "H3", "protocol": f"fused:{fold}", "seed": s, "model": "PACEX2", "comparator": m,
                             **compare([(A, load(pred, "fused", fold, m, s))], fpr, prep_fpr, cmap, a.B)})
    A = load(pred, "campaign_holdout", "campaign_holdout", "PACEX2", s1)      # campaign hold-out without its largest (chained) family
    if A is not None:
        cl = cmap.reindex(A.uid.astype(str).values).values; keep = cl != pd.Series(cl).value_counts().index[0]; sub = []
        for m in COMP:
            B = load(pred, "campaign_holdout", "campaign_holdout", m, s1)
            if B is not None:
                sub.append({"comparator": m, **compare([(A[keep].reset_index(drop=True), B[keep].reset_index(drop=True))], f1, prep_f1, cmap, a.B)})
        pd.DataFrame(sub).to_csv(out / "campaign_holdout_without_largest_family.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "campaign_bootstrap.csv", index=False)
    print("written", out / "campaign_bootstrap.csv", len(rows), "comparisons")


if __name__ == "__main__":
    main()
