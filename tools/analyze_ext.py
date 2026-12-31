"""Tables, figures and report of the extension (exploratory). Reads r1 and r2 predictions; writes results_r2/.

    python tools/analyze_ext.py --pred predictions_r2,predictions_r1 --map results_r2/tables/message_clusters.csv.gz --out results_r2
Predictions of r2 are read first, those of r1 complete them (baselines and DistilBERT of the seeds already run).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import cluster_bootstrap as C  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from src.models.pacex2_gates import GATES  # noqa: E402

FOLD = {"within": "within_pooled", "temporal": "temporal", "campaign_holdout": "campaign_holdout", "fused": "modern_all"}
CONTRASTS = [("novelty, both regimes", "PACEX2", "G_both_static"), ("interactions only, both regimes", "PACEX2", "G_both_main"),
             ("novelty, random regime", "G_rand_full", "G_rand_static"), ("novelty, corpus regime", "G_loco_full", "G_loco_static"),
             ("second regime, no novelty (vs random)", "G_both_static", "G_rand_static"), ("second regime, no novelty (vs corpus)", "G_both_static", "G_loco_static"),
             ("second regime, with novelty (vs random)", "PACEX2", "G_rand_full"), ("campaign folds instead of random folds", "G_camp_full", "PACEX2"),
             ("novelty, campaign folds", "G_camp_full", "G_camp_static")]
LIN = ["mnb", "logreg", "linsvm", "tfidf_word", "gbm"]


def f1p(d):
    y, h = d.y.values == 1, d.p.values >= .5
    tp = (h & y).sum(); return 2 * tp / max(2 * tp + (h & ~y).sum() + (~h & y).sum(), 1)


def fprp(d):
    n = d.y.values == 0; return float((d.p.values[n] >= .5).mean())


def recall_at(y, p, f):
    neg = np.sort(p[y == 0])[::-1]; k = int(np.floor(f * len(neg)))          # at most a share f of the legitimate mail is above the threshold
    return float((p[y == 1] > neg[k]).mean()) if len(neg) else np.nan


class Store:
    def __init__(self, dirs):
        self.dirs, self.c = dirs, {}
        self.idx = {}
        for d in reversed(dirs):
            for f in list(Path(d).glob("*/*.pkl")) + list(Path(d).glob("*/*.csv.gz")):
                a, m, s = f.name.replace(".csv.gz", "").replace(".pkl", "").rsplit("__", 2)
                self.idx[(f.parent.name, a, m, int(s[1:]))] = f
        self.loco = sorted({k[1] for k in self.idx if k[0] == "loco"}); self.loto = sorted({k[1] for k in self.idx if k[0] == "loto"})

    def get(self, p, f, m, s):
        k = (p, f, m, s)
        if k not in self.idx: return None
        fn = self.idx[k]
        d = pd.read_pickle(fn) if fn.suffix == ".pkl" else pd.read_csv(fn, low_memory=False)
        return d[["uid", "y", "p", "source", "semantic_class"]]

    def models(self): return sorted({k[2] for k in self.idx})

    def seeds(self, p, m, f=None): return sorted({k[3] for k in self.idx if k[0] == p and k[2] == m and (f is None or k[1] == f)})

    def frames(self, p, m, s):
        out = [self.get(p, f, m, s) for f in (self.loco if p == "loco" else [FOLD[p]])]
        return None if any(o is None for o in out) else out


_W: dict = {}


def _one(i):
    meta, p, A, B, s, metric = _W["t"][i]; fa, fb = _W["st"].frames(p, A, s), _W["st"].frames(p, B, s)
    if not fa or not fb: return None
    f, g = (C.f1, C.prep_f1) if metric == "F1" else (C.fpr, C.prep_fpr)
    return {**meta, "protocol": p, "seed": s, "metric": metric, **C.compare(list(zip(fa, fb)), f, g, _W["cmap"], _W["B"], levels=("cluster",))}


def comparisons(st, cmap, tasks, B):
    """[(columns, protocol, model A, model B, seed, F1 or FPR)] -> table of paired differences, in parallel."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    _W.update(st=st, cmap=cmap, t=tasks, B=B); n = min(len(tasks), max(1, (os.cpu_count() or 2) - 1))
    if n <= 1: r = [_one(i) for i in range(len(tasks))]
    else:
        with ProcessPoolExecutor(n, mp_context=get_context("fork")) as ex: r = list(ex.map(_one, range(len(tasks))))
    return pd.DataFrame([x for x in r if x])


def md(t):
    t = t.copy()
    for c in t.columns:
        t[c] = t[c].map(lambda v: "" if (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}" if isinstance(v, float) else str(v).replace("|", "\\|"))
    return "\n".join(["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)] + ["| " + " | ".join(r) + " |" for r in t.values])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions_r2,predictions_r1"); ap.add_argument("--map", default="results_r2/tables/message_clusters.csv.gz")
    ap.add_argument("--out", default="results_r2"); ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    st = Store(a.pred.split(",")); T = Path(a.out, "tables"); F = Path(a.out, "figures"); T.mkdir(parents=True, exist_ok=True); F.mkdir(parents=True, exist_ok=True)
    cm = pd.read_csv(a.map, dtype=str); cmap = pd.Series(cm.cluster.values, index=cm.uid.values)
    models = [m for m in st.models()]
    # ---- one row per (model, seed): every protocol
    rows = []
    for m in models:
        for s in sorted({k[3] for k in st.idx if k[2] == m}):
            r = {"model": m, "seed": s}
            for p in ("within", "temporal", "campaign_holdout"):
                d = st.frames(p, m, s)
                if d: r[f"{p}_f1"] = f1p(d[0])
            d = st.frames("fused", m, s)
            if d: r["modern_f1"], r["modern_fpr"] = f1p(d[0]), fprp(d[0])
            d = st.frames("loco", m, s)
            if d: v = [f1p(x) for x in d]; r["loco_mean_f1"], r["loco_worst_f1"] = float(np.mean(v)), float(np.min(v))
            for f in st.loto:
                d = st.get("loto", f, m, s)
                if d is not None:
                    n = f.split("__")[-1]; y, q = d.y.values, d.p.values
                    r[f"{n}_pr_auc"] = average_precision_score(y, q); r[f"{n}_recall_fpr1"] = recall_at(y, q, .01); r[f"{n}_recall_fpr01"] = recall_at(y, q, .001)
            for p in ("within", "temporal"):
                d = st.frames(p, m, s)
                if d:
                    k = d[0][d[0].semantic_class.isin(["phishing", "legitimate"])]; y, q = k.y.values, k.p.values
                    if y.sum() >= 20:
                        r[f"{p}_phish_pr_auc"], r[f"{p}_phish_roc_auc"] = average_precision_score(y, q), roc_auc_score(y, q)
                        r[f"{p}_phish_recall_fpr1"], r[f"{p}_phish_recall_fpr01"] = recall_at(y, q, .01), recall_at(y, q, .001)
            rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(T / "ext_all_runs.csv", index=False)
    met = [c for c in R.columns if c not in ("model", "seed")]
    lines = ["# Extension of PACE-X v2.1 (exploratory, tag r2)", "", "Computed after the confirmatory analysis; no verdict of H1-H4 is changed by these tables.", ""]
    # ---- check: PACE-X v2.1 refitted against r1
    chk = []; one = Store([a.pred.split(",")[0]]); r1 = Store([a.pred.split(",")[-1]])
    if len(a.pred.split(",")) > 1:
        for k in one.idx:
            if k[2] == "PACEX2" and k in r1.idx:
                x, y = one.get(*k), r1.get(*k)
                chk.append({"protocol": k[0], "fold": k[1], "seed": k[3], "messages": len(x), "max_abs_diff": float(np.abs(x.p.values - y.p.values).max()),
                            "decisions_changed": int(((x.p.values >= .5) != (y.p.values >= .5)).sum())})
        if chk: chk = pd.DataFrame(chk); chk.to_csv(T / "ext_reference_check.csv", index=False); lines += ["## Reference check: PACE-X v2.1 refitted against r1", "", md(chk), ""]
    # ---- gates
    G = R[R.model.isin(GATES)]; cols = [c for c in ["within_f1", "loco_mean_f1", "loco_worst_f1", "temporal_f1", "campaign_holdout_f1", "modern_f1", "modern_fpr", "Nazario_recall_fpr1"] if c in R]
    if G.model.nunique() > 1:
        s0 = G[G.model == "G_both_static"].seed.unique(); g = G[G.seed.isin(s0)].groupby("model")[cols].mean().reindex([m for m in GATES if m in set(G.model)])
        g.insert(0, "seeds", G[G.seed.isin(s0)].groupby("model").seed.nunique()); g.reset_index().to_csv(T / "ext_gates.csv", index=False)
        lines += ["## Gate study: same experts, same CBR, different gates", "", md(g.reset_index()), ""]
        con = comparisons(st, cmap, [({"contrast": name, "A": A, "B": B}, p, A, B, s, k) for name, A, B in CONTRASTS for p in ("within", "loco", "temporal", "campaign_holdout", "fused")
                                     for s in sorted(set(st.seeds(p, A)) & set(st.seeds(p, B))) for k in (("F1", "FPR") if p == "fused" else ("F1",))], a.B)
        con.to_csv(T / "ext_gate_contrasts.csv", index=False)
        lines += ["## Paired contrasts (A - B), 95% intervals by campaign family", "", md(con[["contrast", "protocol", "seed", "metric", "delta", "cluster_lo", "cluster_hi"]]), ""]
    # ---- CBR on the baselines
    B = R[R.model.isin(LIN + [f"{m}_cbr" for m in LIN] + ["PACEX2", "PACEX2_wo_CBR", "transformer"])]
    if B.model.str.endswith("_cbr").any():
        s0 = B[B.model == "linsvm_cbr"].seed.unique(); b = B[B.seed.isin(s0)].groupby("model")[cols].mean(); b.reset_index().to_csv(T / "ext_cbr_baselines.csv", index=False)
        lines += ["## Baselines with and without corpus-balanced reweighting", "", md(b.reset_index()), ""]
        h = comparisons(st, cmap, [({"comparator": m}, "fused", "PACEX2", m, s, "FPR") for m in [z for x in LIN for z in (x, f"{x}_cbr")] for s in st.seeds("fused", m)], a.B); h.to_csv(T / "ext_h3_against_cbr_baselines.csv", index=False)
        lines += ["## False-positive rate on modern legitimate mail: PACE-X v2.1 minus comparator", "", md(h[["comparator", "seed", "delta", "cluster_lo", "cluster_hi"]]), ""]
    # ---- seeds
    n = R.groupby("model").seed.nunique(); many = n[n >= 3].index
    if len(many):
        t = R[R.model.isin(many)].groupby("model")[met].agg(["mean", "std", "count"]); t.columns = [f"{x}_{y}" for x, y in t.columns]
        t.reset_index().to_csv(T / "ext_seeds_mean_sd.csv", index=False)
        from scipy import stats
        d = []
        for m in [x for x in many if x not in ("PACEX2",)]:
            for c in met:
                q = R[R.model == "PACEX2"].set_index("seed")[c].sub(R[R.model == m].set_index("seed")[c]).dropna()
                if len(q) >= 3:
                    sd = q.std(ddof=1); half = stats.t.ppf(.975, len(q) - 1) * sd / np.sqrt(len(q))
                    d.append({"comparator": m, "metric": c, "seeds": len(q), "mean_diff": q.mean(), "sd": sd, "lo": q.mean() - half, "hi": q.mean() + half, "seeds_positive": int((q > 0).sum())})
        if d:
            d = pd.DataFrame(d); d.to_csv(T / "ext_seed_paired_differences.csv", index=False)
            lines += ["## PACE-X v2.1 minus comparator over training seeds (t interval)", "", md(d[d.metric.isin(cols)]), ""]
    tx = R[R.model.str.startswith("tx_") | R.model.isin(["transformer", "PACEX2"])]
    if tx.model.str.startswith("tx_").any():
        s0 = tx[tx.model.str.startswith("tx_")].seed.unique(); t = tx[tx.seed.isin(s0)].groupby("model")[cols].mean().reset_index()
        t.to_csv(T / "ext_transformers.csv", index=False); lines += ["## Fine-tuned encoders", "", md(t), ""]
    # ---- figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
    if G.model.nunique() > 1 and len(con):
        q = con[(con.metric == "F1") & con.contrast.isin([c[0] for c in CONTRASTS[:5]])]; ps = [p for p in ("within", "loco", "temporal", "campaign_holdout", "fused") if p in set(q.protocol)]
        fig, ax = plt.subplots(1, len(ps), figsize=(7.2, 2.6), sharey=True, squeeze=False)
        names = [c[0] for c in CONTRASTS[:5]]
        for x, p in zip(ax[0], ps):
            for i, c in enumerate(names):
                w = q[(q.protocol == p) & (q.contrast == c)]
                for j, r in enumerate(w.itertuples()):
                    yy = i + (j - (len(w) - 1) / 2) * .2; x.plot([r.cluster_lo, r.cluster_hi], [yy, yy], color="#6B6B6B", lw=1); x.plot(r.delta, yy, "o", ms=3.5, color="#1f5a94")
            x.axvline(0, color="k", lw=.6); x.set_title(p.replace("_", " "), loc="left", fontsize=8); x.margins(.06)
        ax[0][0].set_yticks(range(len(names))); ax[0][0].set_yticklabels(names); ax[0][0].invert_yaxis(); fig.supxlabel("Difference in F1 (one point per training seed; bars: 95% interval by campaign family)", fontsize=8)
        fig.savefig(F / "ext_gate_contrasts.png"); plt.close(fig)
    f = T / "campaign_bootstrap.csv"
    if f.exists():
        b = pd.read_csv(f); q = b[(b.analysis == "F1") & b.protocol.isin(["loco", "temporal", "campaign_holdout"])].reset_index(drop=True)
        if len(q):
            fig, ax = plt.subplots(figsize=(5.2, .2 * len(q) + .8))
            for i, r in q.iterrows():
                ax.plot([r.message_lo, r.message_hi], [i - .15] * 2, color="#9a9a9a", lw=2); ax.plot([r.cluster_lo, r.cluster_hi], [i + .15] * 2, color="#1f5a94", lw=2); ax.plot(r.delta, i, "k|", ms=7)
            ax.set_yticks(range(len(q))); ax.set_yticklabels([f"{r.protocol.replace('_', ' ')}: vs {r.comparator}" for r in q.itertuples()]); ax.invert_yaxis(); ax.axvline(0, color="k", lw=.6)
            ax.plot([], [], color="#9a9a9a", lw=2, label="messages resampled"); ax.plot([], [], color="#1f5a94", lw=2, label="campaign families resampled")
            ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12), ncols=2); ax.set_xlabel("Difference in F1, PACE-X v2.1 minus comparator (95% interval)"); fig.savefig(F / "ext_cluster_vs_message_bootstrap.png"); plt.close(fig)
    Path(a.out, "REPORT.md").write_text("\n".join(lines), encoding="utf-8"); print("written", Path(a.out, "REPORT.md"))


if __name__ == "__main__":
    main()
