"""Post-hoc analyses reported in the manuscript (Sections 6.3, 6.4, 6.10, 6.11).

Reproduces, from the released per-message predictions (predictions_v21_csv.zip):
  results/tables/posthoc/bootstrap_ci_shift.csv     paired bootstrap F1 intervals (exploratory)
  results/tables/posthoc/recall_by_threat_class.csv recall by phishing / fraud / spam, FPR on legitimate
  results/tables/posthoc/aurc_risk_coverage.csv     area under the risk-coverage curve
  results/tables/posthoc/pacex2_gate_weights.csv    NCS gate coefficients of the 15 PACE-X v2.1 fits
  results/tables/posthoc/fused_modern_per_source.csv
  results/tables/posthoc/selective_prediction_pacex2.csv
  results/figures/fig_forest_dF1.png, fig_gate_weights.png, fig_risk_coverage.png

Usage:
  python tools/posthoc_analysis.py --pred predictions_v21 --meta predictions_v21_meta --out results
where --pred is the unzipped release asset (folders within/, fused/, loco/, temporal/, campaign_holdout/
holding *.csv.gz) and --meta the folder with the *.meta.json files.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["PACEX2", "PACEX2_ID", "transformer", "mnb", "logreg", "linsvm", "tfidf_word"]
FOLDS = ["CEAS_08", "Enron", "Ling", "SpamAssasin", "TREC_05", "TREC_06", "TREC_07"]
SEEDS = (3407, 777, 1234)
B, RNG_SEED = 2000, 20261212


SHIFT_SEED = 42   # set in main(): the pre-registered 3407 when its predictions exist, else 42


def load(pred, proto, test, model, seed):
    """Per-message predictions: release format (*.csv.gz) or run format (*.pkl)."""
    base = Path(pred) / proto / f"{test}__{model}__s{seed}"
    for ext, rd in ((".csv.gz", pd.read_csv), (".pkl", pd.read_pickle)):
        f = base.with_name(base.name + ext)
        if f.exists():
            return rd(f)
    return None


def f1(y, yh):
    tp = ((yh == 1) & (y == 1)).sum(); fp = ((yh == 1) & (y == 0)).sum(); fn = ((yh == 0) & (y == 1)).sum()
    return 2 * tp / (2 * tp + fp + fn)


def bootstrap(pred):
    ss = SHIFT_SEED
    sets = {"LOCO (7 folds, macro)": [{m: load(pred, "loco", "loco__" + fo, m, ss) for m in MODELS} for fo in FOLDS],
            "Temporal": [{m: load(pred, "temporal", "temporal", m, ss) for m in MODELS}],
            "Campaign hold-out": [{m: load(pred, "campaign_holdout", "campaign_holdout", m, ss) for m in MODELS}]}
    for s in SEEDS:
        sets[f"FUSED modern s{s}"] = [{m: load(pred, "fused", "modern_all", m, s) for m in MODELS}]
    rng = np.random.default_rng(RNG_SEED); rows = []
    for k in list(sets):                    # a protocol or a model without predictions is skipped and reported
        gs = [g for g in sets[k] if all(g[m] is not None for m in MODELS)]
        if len(gs) < len(sets[k]):
            print(f"bootstrap: {k}: {len(sets[k]) - len(gs)} of {len(sets[k])} fold(s) skipped (predictions missing)")
        sets[k] = gs
        if not gs:
            del sets[k]
    for k, gs in sets.items():
        for g in gs:  # paired design: same messages, same order for every model
            ys = [g[m]["y"].values for m in MODELS]
            assert all(np.array_equal(ys[0], y) for y in ys), k
        idx = [rng.integers(0, len(g["PACEX2"]), size=(B, len(g["PACEX2"]))) for g in gs]
        boot, point = {}, {}
        for m in MODELS:
            ys = [g[m]["y"].values for g in gs]; yh = [(g[m]["p"].values >= 0.5).astype(int) for g in gs]
            point[m] = np.mean([f1(y, h) for y, h in zip(ys, yh)])
            bs = np.zeros(B)
            for y, h, ii in zip(ys, yh, idx):
                Y, H = y[ii], h[ii]
                tp = ((H == 1) & (Y == 1)).sum(1); fp = ((H == 1) & (Y == 0)).sum(1); fn = ((H == 0) & (Y == 1)).sum(1)
                bs += 2 * tp / (2 * tp + fp + fn)
            boot[m] = bs / len(gs)
        for m in MODELS:
            r = dict(set=k, model=m, n=sum(len(g[m]) for g in gs), F1=point[m],
                     lo=np.percentile(boot[m], 2.5), hi=np.percentile(boot[m], 97.5))
            if m != "PACEX2":
                d = boot["PACEX2"] - boot[m]
                r.update(dF1=point["PACEX2"] - point[m], d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5),
                         p_boot=min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))
            rows.append(r)
    return pd.DataFrame(rows)


def perclass(df):
    yh = (df.p.values >= 0.5).astype(int); out = {}
    for c in ["phishing", "advance_fee_fraud", "spam"]:
        m = df.semantic_class.values == c
        out[c] = yh[m].mean() if m.any() else np.nan; out["n_" + c] = int(m.sum())
    lg = df.y.values == 0; out["FPR_legit"] = yh[lg].mean(); out["n_legit"] = int(lg.sum())
    return out


def threat_classes(pred):
    rows = []
    for m in ["PACEX2", "PACEX2_ID", "transformer", "mnb", "logreg", "linsvm"]:
        rs = [perclass(load(pred, "within", "within_pooled", m, s)) for s in SEEDS]
        r = {k: np.mean([x[k] for x in rs]) for k in rs[0]}; r.update(protocol="Grouped locked test (3 seeds)", model=m); rows.append(r)
        lo = [d for d in (load(pred, "loco", "loco__" + fo, m, SHIFT_SEED) for fo in FOLDS) if d is not None]
        if lo:
            r = perclass(pd.concat(lo)); r.update(protocol=f"LOCO pooled ({len(lo)} folds)", model=m); rows.append(r)
        t = load(pred, "temporal", "temporal", m, SHIFT_SEED)
        if t is not None:
            r = perclass(t); r.update(protocol="Temporal", model=m); rows.append(r)
    return pd.DataFrame(rows)


def risk_coverage(df):
    conf = np.abs(df.p.values - 0.5); err = ((df.p.values >= 0.5).astype(int) != df.y.values).astype(float)
    e = err[np.argsort(-conf, kind="stable")]; n = len(e)
    cov = np.arange(1, n + 1) / n; risk = np.cumsum(e) / np.arange(1, n + 1)
    return cov, risk, risk.mean()


TESTS = {"FUSED locked test": ("fused", "zenodo_locked_test"), "FUSED modern test": ("fused", "modern_all"),
         "Legacy-trained, modern test": ("within", "ext_modern_all")}


def aurc(pred):
    rows, curves = [], {}
    for lab, (proto, test) in TESTS.items():
        for m in ["PACEX2", "transformer", "linsvm", "logreg"]:
            a = []
            for s in SEEDS:
                cov, risk, v = risk_coverage(load(pred, proto, test, m, s)); a.append(v)
                if s == 3407: curves[(lab, m)] = (cov, risk)
            rows.append(dict(test=lab, model=m, AURC_mean=np.mean(a), AURC_sd=np.std(a)))
    return pd.DataFrame(rows), curves


def gate_weights(meta):
    g = []
    for f in sorted(Path(meta).glob("*/*__PACEX2__s*.meta.json")):
        m = json.loads(f.read_text()); w = json.loads(m["gate"]) if isinstance(m["gate"], str) else dict(m["gate"])
        w.pop("_novelty_kind", None); w["fit"] = f.parent.name + "/" + f.name.replace(".meta.json", ""); w["tau"] = m.get("tau"); g.append(w)
    G = pd.DataFrame(g)
    return G.drop_duplicates(subset=[c for c in G.columns if c != "fit"])  # within test sets share one fit per seed


def per_source_and_selective(pred):
    out = []
    for model in ["PACEX2", "PACEX2_ID", "transformer", "linsvm", "logreg"]:
        for s in SEEDS:
            df = load(pred, "fused", "modern_all", model, s); yh = (df.p >= 0.5).astype(int)
            for src, g in df.groupby("source"):
                neg, pos = g.y == 0, g.y == 1
                out.append(dict(model=model, seed=s, source=src, n=len(g),
                                fpr=float(yh[g.index][neg].mean()) if neg.any() else np.nan,
                                recall=float(yh[g.index][pos].mean()) if pos.any() else np.nan))
    ps = pd.DataFrame(out).groupby(["source", "model"])[["n", "fpr", "recall"]].mean().reset_index()
    rows = []
    for proto, ts in [("fused", "zenodo_locked_test"), ("fused", "modern_all"), ("within", "within_pooled"),
                      ("within", "ext_modern_all"), ("within", "ext_hf_drorrabin")]:
        for model in ["PACEX2", "PACEX2_ID"]:
            for s in SEEDS:
                df = load(pred, proto, ts, model, s); a = df.abstain.values == 1
                yhat = (df.p.values >= 0.5).astype(int); y = df.y.values
                rows.append(dict(protocol=proto, testset=ts, model=model, seed=s, n=len(df), coverage=1 - a.mean(),
                                 error_all=(yhat != y).mean(), error_accepted=(yhat[~a] != y[~a]).mean()))
    sel = pd.DataFrame(rows).groupby(["protocol", "testset", "model"])[["n", "coverage", "error_all", "error_accepted"]].mean().reset_index()
    return ps, sel


def figures(ci, G, curves, figdir):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False})
    name = {"transformer": "DistilBERT", "mnb": "Multinomial NB", "logreg": "Logistic regression", "linsvm": "Linear SVM"}
    col = {"transformer": "#1f5fa8", "mnb": "#7a7a7a", "logreg": "#b8860b", "linsvm": "#6a3d9a"}
    mk = {"transformer": "o", "mnb": "s", "logreg": "^", "linsvm": "D"}
    sets = ["LOCO (7 folds, macro)", "Temporal", "Campaign hold-out", "FUSED modern s3407", "FUSED modern s777", "FUSED modern s1234"]
    lab = ["LOCO (mean of 7)", "Temporal", "Campaign hold-out", "FUSED modern, seed 3407", "FUSED modern, seed 777", "FUSED modern, seed 1234"]
    comps = list(name)
    fig, ax = plt.subplots(figsize=(6.3, 3.5)); ypos = []
    for i, sname in enumerate(sets):
        base = i * (len(comps) + 1.2)
        for j, c in enumerate(comps):
            sel = ci[(ci.set == sname) & (ci.model == c)]
            if sel.empty:                     # protocol without predictions: left blank in the figure
                continue
            r = sel.iloc[0]
            ax.errorbar(r.dF1, -(base + j), xerr=[[r.dF1 - r.d_lo], [r.d_hi - r.dF1]], fmt=mk[c], color=col[c],
                        ms=4, lw=1, capsize=0, label=name[c] if i == 0 else None)
        ypos.append(-(base + 1.5))
    ax.axvline(0, color="#444444", lw=0.8, ls="--"); ax.set_yticks(ypos); ax.set_yticklabels(lab)
    ax.set_xlabel("F1 of PACE-X v2.1 minus F1 of comparator")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4); ax.margins(y=0.03)
    ax.text(0.99, 0.02, "favours PACE-X v2.1 →", transform=ax.transAxes, ha="right", va="bottom", color="#6B6B6B", fontsize=8)
    fig.savefig(figdir / "fig_forest_dF1.png"); plt.close(fig)

    exp = ["svm", "emb", "cue_gbm", "nbsvm", "mnb", "lr_char"]
    en = ["Linear SVM", "Embedding LR", "Cue HGB", "NB-SVM", "Multinomial NB", "Char-n-gram LR"]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True); rng = np.random.default_rng(1)
    for ax, (suf, title) in zip(axs, [("", "Expert weight"), ("*novelty", "Expert × novelty weight")]):
        for k, e in enumerate(exp):
            if e + suf not in G:              # expert absent from this run (e.g. no embedding model)
                continue
            v = G[e + suf].values
            ax.scatter(v, k + rng.uniform(-0.15, 0.15, len(v)), s=10, color="#1f5fa8", alpha=0.55, lw=0)
            ax.plot([np.median(v)] * 2, [k - 0.3, k + 0.3], color="black", lw=1.6)
        ax.axvline(0, color="#444444", lw=0.8, ls="--"); ax.set_xlabel(title + " (standardised)"); ax.margins(0.06)
    axs[0].set_yticks(range(len(exp))); axs[0].set_yticklabels(en); axs[0].invert_yaxis()
    for ax, l in zip(axs, "ab"): ax.text(-0.12 if l == "a" else -0.04, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.subplots_adjust(wspace=0.08); fig.savefig(figdir / "fig_gate_weights.png"); plt.close(fig)

    mc = {"PACEX2": "#c2185b", "transformer": "#1f5fa8", "linsvm": "#6a3d9a", "logreg": "#b8860b"}
    mn = {"PACEX2": "PACE-X v2.1", "transformer": "DistilBERT", "linsvm": "Linear SVM", "logreg": "Logistic regression"}
    ls = {"PACEX2": "-", "transformer": "--", "linsvm": ":", "logreg": "-."}
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.6))
    for k, (ax, t) in enumerate(zip(axs, TESTS)):
        for m in mc:
            cov, risk = curves[(t, m)]; msk = cov >= 0.5
            ax.plot(cov[msk], risk[msk] * 100, ls[m], color=mc[m], lw=1.6 if m == "PACEX2" else 1.0, label=mn[m])
        ax.set_xlabel("Coverage"); ax.set_title(t, fontsize=8, loc="left"); ax.set_xlim(0.5, 1.0); ax.set_ylim(bottom=0)
        ax.text(-0.22, 1.04, "abc"[k], transform=ax.transAxes, fontweight="bold", fontsize=10)
    axs[0].set_ylabel("Selective error (%)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4)
    fig.subplots_adjust(wspace=0.32); fig.savefig(figdir / "fig_risk_coverage.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions_v21"); ap.add_argument("--meta", default="predictions_v21_meta")
    ap.add_argument("--out", default="results")
    ap.add_argument("--shift_seed", type=int, default=None,
                    help="seed of LOCO/temporal/campaign hold-out (default: 3407 if its predictions exist, else 42)")
    a = ap.parse_args()
    global SHIFT_SEED
    SHIFT_SEED = a.shift_seed or (3407 if load(a.pred, "temporal", "temporal", "PACEX2", 3407) is not None else 42)
    print("shift protocols: seed", SHIFT_SEED)
    tdir = Path(a.out) / "tables" / "posthoc"; fdir = Path(a.out) / "figures"; tdir.mkdir(parents=True, exist_ok=True); fdir.mkdir(parents=True, exist_ok=True)
    ci = bootstrap(a.pred); ci.round(4).to_csv(tdir / "bootstrap_ci_shift.csv", index=False)
    threat_classes(a.pred).round(4).to_csv(tdir / "recall_by_threat_class.csv", index=False)
    au, curves = aurc(a.pred); au.round(5).to_csv(tdir / "aurc_risk_coverage.csv", index=False)
    G = gate_weights(a.meta); G.round(3).to_csv(tdir / "pacex2_gate_weights.csv", index=False)
    ps, sel = per_source_and_selective(a.pred)
    ps.round(4).to_csv(tdir / "fused_modern_per_source.csv", index=False); sel.round(4).to_csv(tdir / "selective_prediction_pacex2.csv", index=False)
    figures(ci, G, curves, fdir)
    print("written to", tdir, "and", fdir)


if __name__ == "__main__":
    main()
