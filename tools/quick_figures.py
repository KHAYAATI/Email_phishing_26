"""Figures and tables of a v2.1 run (quick or full): data description + results.

    python tools/quick_figures.py --tag quick [--config configs/project.yaml]
Writes results/figures/<tag>_figNN_*.png (300 dpi) and results/tables/<tag>_table_*.csv. Every figure is drawn from
files written by the run (emails_audited.pkl, external_all.pkl, <tag>_results.csv, predictions_<tag>/); a figure whose
input is missing is skipped and listed, never drawn from invented numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (auc, confusion_matrix, precision_recall_curve, roc_curve)  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAME = {"PACEX2": "PACE-X v2.1", "PACEX2_ID": "PACE-X v2.1-ID", "PACEX_full": "PACE-X v1", "transformer": "DistilBERT",
        "emb_lr": "MiniLM+LR", "linsvm": "Linear SVM", "logreg": "Log. reg.", "mlp": "MLP", "gbm": "LightGBM",
        "tfidf_word": "TF-IDF LR", "rf": "Random forest", "mnb": "Multin. NB"}
ORDER = list(NAME)
# ablation variants: readable row labels in the heatmaps and the cost figure. Kept apart from NAME, whose keys select
# the main models of the bar charts.
VARIANT = {"PACEX2_plus_CAP": "v2.1 + CAP", "PACEX2_wo_CBR": "v2.1 w/o CBR", "PACEX2_wo_SCV": "v2.1 w/o Cue-HGB expert",
           "PACEX2_wo_EMB": "v2.1 w/o embedding expert", "PACEX2_loco_stack": "v2.1 LOCO-only gate",
           "PACEX2_random_stack": "v2.1 random-OOF gate", "PACEX2_novelty_maha": "v2.1 Mahalanobis novelty",
           "PACEX2_mean_fusion": "v2.1 mean fusion"}
COL = {"PACEX2": "#D55E00", "PACEX2_ID": "#8c2d04", "PACEX_full": "#f2a272", "transformer": "#0072B2", "emb_lr": "#56B4E9",
       "linsvm": "#009E73", "logreg": "#66c2a5", "mnb": "#CC79A7", "mlp": "#999999", "gbm": "#E69F00", "tfidf_word": "#7f7f7f",
       "rf": "#bcbd22"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


class Fig:
    def __init__(self, tag):
        self.tag = tag
        self.fdir = ROOT / "results" / "figures"; self.fdir.mkdir(parents=True, exist_ok=True)
        self.tdir = ROOT / "results" / "tables"; self.tdir.mkdir(parents=True, exist_ok=True)
        self.n = 0; self.made, self.skipped = [], []

    def save(self, fig, name):
        self.n += 1
        f = self.fdir / f"{self.tag}_fig{self.n:02d}_{name}.png"
        fig.savefig(f); plt.close(fig); self.made.append(f)

    def table(self, df, name):
        f = self.tdir / f"{self.tag}_table_{name}.csv"
        df.to_csv(f); return df


def nm(m):
    return NAME.get(m, VARIANT.get(m, m))


def _models(ms):
    return [m for m in ORDER if m in set(ms)] + sorted(set(ms) - set(ORDER))


# ------------------------------------------------------------------------------------------------ data figures
def data_figures(F: Fig, proc: Path):
    tabs = {}
    f = proc / "emails_audited.pkl"
    if not f.exists():
        F.skipped.append("data figures (emails_audited.pkl missing)"); return tabs
    d = pd.read_pickle(f)
    d = d[~d["role"].astype(str).str.startswith("external")]
    lab = np.where(d["label"].values == 1, "malicious", "legitimate")
    body = d["body_text"] if "body_text" in d else d["body"]
    blen = body.astype(str).str.len().values
    def _nurl(u):
        if isinstance(u, str):
            return len([t for t in u.replace(",", " ").split() if "." in t or "http" in t])
        return len(u) if hasattr(u, "__len__") else 0
    nurl = d["url_list"].map(_nurl).values if "url_list" in d else np.zeros(len(d))
    comp = pd.crosstab(d["source"], lab)
    comp["total"] = comp.sum(1); comp["malicious_rate"] = (comp.get("malicious", 0) / comp["total"]).round(4)
    comp["median_chars"] = pd.Series(blen, index=d.index).groupby(d["source"]).median()
    comp["share_with_url"] = pd.Series(nurl > 0, index=d.index).groupby(d["source"]).mean().round(4)
    tabs["development_corpora"] = F.table(comp.sort_values("total", ascending=False), "development_corpora")

    # pies: corpus share + class share
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    s = comp["total"].sort_values(ascending=False)
    top = s.iloc[:8]; other = s.iloc[8:].sum()
    if other > 0:
        top = pd.concat([top, pd.Series({"other": other})])
    w0, _, _ = ax[0].pie(top.values, autopct=lambda p: f"{p:.1f}%" if p > 3 else "", pctdistance=0.78, textprops={"fontsize": 8},
                         wedgeprops={"linewidth": 1, "edgecolor": "white"})
    ax[0].legend(w0, [f"{k} ({v:,})" for k, v in top.items()], fontsize=7, loc="center left", bbox_to_anchor=(0.95, 0.5), frameon=False)
    ax[0].set_title("(a) Development pool by corpus")
    cls = pd.Series(lab).value_counts()
    ax[1].pie(cls.values, labels=[f"{k}\n{v:,}" for k, v in cls.items()], autopct="%1.1f%%",
              colors=[{"legitimate": "#009E73", "malicious": "#D55E00"}[k] for k in cls.index],
              wedgeprops={"linewidth": 1, "edgecolor": "white", "width": 0.45})
    ax[1].set_title("(b) Class balance (usable e-mails)")
    if "semantic_class" in d:
        sc = d["semantic_class"].astype(str).value_counts()
        w2, _, _ = ax[2].pie(sc.values, autopct=lambda p: f"{p:.1f}%" if p > 3 else "", textprops={"fontsize": 8},
                             wedgeprops={"linewidth": 1, "edgecolor": "white"})
        ax[2].legend(w2, [f"{k} ({v:,})" for k, v in sc.items()], fontsize=7, loc="center left", bbox_to_anchor=(0.95, 0.5), frameon=False)
        ax[2].set_title("(c) Semantic classes")
    else:
        ax[2].axis("off")
    F.save(fig, "pies_development_pool")

    # stacked bars per corpus
    fig, ax = plt.subplots(figsize=(12, 4.5))
    c2 = comp.sort_values("total", ascending=False)
    ax.bar(c2.index, c2.get("legitimate", 0), color="#009E73", label="legitimate")
    ax.bar(c2.index, c2.get("malicious", 0), bottom=c2.get("legitimate", 0), color="#D55E00", label="malicious")
    ax.set_ylabel("usable e-mails"); ax.legend(); ax.tick_params(axis="x", rotation=35)
    ax.set_title("Usable e-mails per corpus and class after the leakage audit")
    F.save(fig, "bars_corpus_class")

    # histograms: length + URLs by class
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    bins = np.logspace(1, 5.3, 60)
    for k, c in [("legitimate", "#009E73"), ("malicious", "#D55E00")]:
        ax[0].hist(np.clip(blen[lab == k], 10, 2e5), bins=bins, alpha=0.55, color=c, label=k, density=True)
        ax[1].hist(np.clip(nurl[lab == k], 0, 30), bins=np.arange(32) - 0.5, alpha=0.55, color=c, label=k, density=True)
    ax[0].set_xscale("log"); ax[0].set_xlabel("body length (characters, log scale)"); ax[0].set_ylabel("density")
    ax[0].set_title("(a) Message length by class"); ax[0].legend()
    ax[1].set_xlabel("number of URLs (clipped at 30)"); ax[1].set_title("(b) URLs per message by class"); ax[1].legend()
    F.save(fig, "hist_length_urls")
    del d

    e = proc / "external_all.pkl"
    if e.exists():
        x = pd.read_pickle(e); x = x[x["usable"]]
        t = pd.crosstab(x["source"], x["semantic_class"].astype(str))
        t["total"] = t.sum(1)
        t["years"] = x.groupby("source")["year"].agg(lambda y: f"{int(y.min())}-{int(y.max())}" if y.notna().any() else "n/a")
        tabs["external_sources"] = F.table(t, "external_sources")
        fig, ax = plt.subplots(1, 2, figsize=(15, 5))
        ax[0].pie(t["total"].values, labels=[f"{i}\n{v:,}" for i, v in t["total"].items()], textprops={"fontsize": 8},
                  wedgeprops={"linewidth": 1, "edgecolor": "white"})
        ax[0].set_title("(a) External / modern sources (usable)")
        yy = x.dropna(subset=["year"])
        if len(yy):
            for s_, g in yy.groupby("source"):
                ax[1].hist(g["year"], bins=np.arange(yy.year.min() - 0.5, yy.year.max() + 1.5), alpha=0.55, label=s_)
            ax[1].set_xlabel("year"); ax[1].set_ylabel("e-mails"); ax[1].legend(fontsize=8)
            ax[1].set_title("(b) Dated external e-mails per year")
        F.save(fig, "external_sources")
    else:
        F.skipped.append("external sources (external_all.pkl missing)")
    return tabs


# ------------------------------------------------------------------------------------------------ results figures
def load_preds(pred: Path, protocol: str, fold: str, seed=None):
    # .pkl (written by the run) or the released .csv.gz copy of the same predictions
    out = {}
    for f in sorted((pred / protocol).glob(f"{fold}__*.pkl")) + sorted((pred / protocol).glob(f"{fold}__*.csv.gz")):
        _, model, s = f.name.replace(".csv.gz", "").replace(".pkl", "").split("__")
        if (seed is None or s == f"s{seed}") and model not in out:
            out[model] = pd.read_pickle(f) if f.suffix == ".pkl" else pd.read_csv(f)
    return out


def result_figures(F: Fig, tag: str):
    tabs = {}
    rf = ROOT / "results" / "tables" / f"{tag}_results.csv"
    if not rf.exists():
        F.skipped.append(f"results figures ({rf.name} missing)"); return tabs
    R = pd.read_csv(rf).drop_duplicates(["protocol", "fold", "model", "seed"], keep="last")
    SHIFT = ["loco", "temporal", "campaign_holdout"]
    Rall = R.copy()
    sh = sorted(R[R.protocol.isin(SHIFT) & R.model.isin(NAME)].seed.unique())
    prim = 3407 if 3407 in sh else (sh[0] if sh else None)
    R = R[~R.protocol.isin(SHIFT) | (R.seed == prim) | ~R.model.isin(NAME)]
    pred = ROOT / f"predictions_{tag}"
    seed = int(R.seed.min())
    mets = [c for c in ["f1", "mcc", "roc_auc", "pr_auc", "recall", "fpr", "ece", "brier"] if c in R]
    w = R[(R.protocol == "within") & (R.fold == "within_pooled") & R.model.isin(NAME)]
    if len(w):
        t = w.groupby("model")[mets].mean().loc[_models(w.model)]
        t.index = [nm(m) for m in t.index]
        tabs["main"] = F.table(t.round(4), "main_grouped_split")
        fig, ax = plt.subplots(figsize=(13, 4.8))
        ks = [k for k in ["f1", "roc_auc", "pr_auc", "recall"] if k in t]
        xx = np.arange(len(t)); wd = 0.8 / len(ks)
        sd = w.groupby("model")[mets].std(ddof=0).reindex(_models(w.model)).fillna(0)
        nseed = w.seed.nunique()
        for i, k in enumerate(ks):
            b = ax.bar(xx + i * wd, t[k], wd, yerr=sd[k].values if nseed > 1 else None, capsize=2,
                       label=k.upper().replace("_", "-"))
        lo = max(0, np.nanmin(t[ks].values) - 0.03)
        ax.set_ylim(lo, 1.0); ax.set_xticks(xx + wd * (len(ks) - 1) / 2); ax.set_xticklabels(t.index, rotation=25, ha="right")
        ax.legend(ncol=len(ks)); ax.set_title(f"Grouped split (locked test set): main metrics, mean over {nseed} seed(s)" + (" ± s.d." if nseed > 1 else ""))
        for i, v in enumerate(t["f1"]):
            ax.text(xx[i], v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        F.save(fig, "bars_main_metrics")

    # F1 / FPR heatmaps over every test set
    for proto in ["within", "fused"]:
        e = R[R.protocol == proto]
        if not len(e):
            continue
        for k, cmap, title in [("f1", "viridis", "F1"), ("fpr", "rocket_r" if False else "magma_r", "False-positive rate"),
                               ("roc_auc", "viridis", "ROC-AUC")]:
            if k not in e:
                continue
            h = e.pivot_table(index="model", columns="fold", values=k)
            if h.isna().all().all():
                continue
            h = h.loc[_models(h.index)]; h.index = [nm(m) for m in h.index]
            first = [c for c in h.columns if c in ("within_pooled", "zenodo_locked_test")]
            h = h[first + [c for c in h.columns if c not in first]]
            h.columns = ["locked test (Zenodo)" if c in first else c.replace("ext_", "").replace("modern_", "modern ") for c in h.columns]
            tabs[f"{proto}_{k}"] = F.table(h.round(4), f"{proto}_{k}_per_testset")
            fig, ax = plt.subplots(figsize=(1.6 + 1.25 * h.shape[1], 0.9 + 0.45 * h.shape[0]))
            im = ax.imshow(h.values, cmap=cmap, aspect="auto", vmin=0, vmax=1)
            for i in range(h.shape[0]):
                for j in range(h.shape[1]):
                    v = h.values[i, j]
                    if not np.isnan(v):
                        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color="white" if (v < 0.5) == (k != "fpr") else "black")
            ax.set_xticks(range(h.shape[1])); ax.set_xticklabels(h.columns, rotation=30, ha="right")
            ax.set_yticks(range(h.shape[0])); ax.set_yticklabels(h.index)
            fig.colorbar(im, ax=ax, fraction=0.03); ax.set_title(f"{title}: {'legacy training, out-of-era tests' if proto == 'within' else 'FUSED training'}")
            F.save(fig, f"heatmap_{proto}_{k}")

    # ROC + PR curves
    for proto, fold, title in [("within", "within_pooled", "locked test set"), ("fused", "modern_all", "FUSED, all modern test e-mails"),
                               ("within", "ext_modern_all", "legacy training, all modern e-mails")]:
        P_ = load_preds(pred, proto, fold, seed)
        P_ = {m: d for m, d in P_.items() if d.y.nunique() == 2}
        if not P_:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        for m in _models(P_):
            d = P_[m]
            fpr, tpr, _ = roc_curve(d.y, d.p); pr, rc, _ = precision_recall_curve(d.y, d.p)
            lw = 2.4 if m.startswith("PACEX2") else 1.3
            ax[0].plot(fpr, tpr, lw=lw, color=COL.get(m), label=f"{nm(m)} ({auc(fpr, tpr):.3f})")
            ax[1].plot(rc, pr, lw=lw, color=COL.get(m), label=f"{nm(m)} ({auc(rc, pr):.3f})")
        ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set_xlabel("false-positive rate"); ax[0].set_ylabel("true-positive rate")
        ax[0].set_title(f"(a) ROC — {title}"); ax[0].legend(fontsize=7, loc="lower right")
        ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title(f"(b) Precision–recall — {title}")
        ax[1].legend(fontsize=7, loc="lower left")
        F.save(fig, f"roc_pr_{proto}_{fold}")

    # confusion matrices + calibration + probability histograms on the locked test set
    P_ = load_preds(pred, "within", "within_pooled", seed)
    if P_:
        ms = _models(P_)
        nc = min(4, len(ms)); nr = int(np.ceil(len(ms) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.3 * nr)); axs = np.atleast_1d(axs).ravel()
        for a, m in zip(axs, ms):
            d = P_[m]; cm = confusion_matrix(d.y, d.p >= 0.5, labels=[0, 1]); cmn = cm / cm.sum(1, keepdims=True)
            a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    a.text(j, i, f"{cm[i, j]:,}\n({cmn[i, j]:.1%})", ha="center", va="center", fontsize=8,
                           color="white" if cmn[i, j] > 0.5 else "black")
            a.set_xticks([0, 1]); a.set_xticklabels(["legit.", "malic."]); a.set_yticks([0, 1]); a.set_yticklabels(["legit.", "malic."])
            a.set_title(nm(m), fontsize=9); a.set_xlabel("predicted"); a.set_ylabel("true")
        for a in axs[len(ms):]:
            a.axis("off")
        fig.suptitle("Confusion matrices on the locked test set (threshold 0.5)"); fig.tight_layout()
        F.save(fig, "confusion_matrices")

        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        bins = np.linspace(0, 1, 11); cal = []
        for m in ms:
            d = P_[m]; idx = np.clip(np.digitize(d.p, bins) - 1, 0, 9)
            g = pd.DataFrame({"b": idx, "p": d.p, "y": d.y}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
            ece = float((g.n * (g.p - g.y).abs()).sum() / g.n.sum()); cal.append({"model": nm(m), "ECE": round(ece, 4)})
            ax[0].plot(g.p, g.y, "o-", ms=3, lw=2.2 if m.startswith("PACEX2") else 1.1, color=COL.get(m), label=f"{nm(m)} (ECE {ece:.3f})")
        ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set_xlabel("mean predicted probability"); ax[0].set_ylabel("observed malicious rate")
        ax[0].set_title("(a) Reliability diagram (10 bins)"); ax[0].legend(fontsize=7)
        tabs["calibration"] = F.table(pd.DataFrame(cal).set_index("model"), "calibration")
        for m in [x for x in ["PACEX2", "transformer", "logreg"] if x in P_]:
            d = P_[m]
            ax[1].hist(d.p[d.y == 0], bins=40, alpha=0.4, density=True, color=COL.get(m), histtype="stepfilled", label=f"{nm(m)} legit.")
            ax[1].hist(d.p[d.y == 1], bins=40, density=True, color=COL.get(m), histtype="step", lw=1.6, label=f"{nm(m)} malic.")
        ax[1].set_yscale("log"); ax[1].set_xlabel("predicted probability of malicious"); ax[1].set_ylabel("density (log)")
        ax[1].set_title("(b) Score distributions by true class"); ax[1].legend(fontsize=7)
        F.save(fig, "calibration_score_hist")

        # novelty (PACE-X v2.1) in-distribution vs external sets
        if "PACEX2" in P_ and "novelty" in P_["PACEX2"]:
            fig, ax = plt.subplots(figsize=(10, 4.5))
            ax.hist(P_["PACEX2"].novelty, bins=60, density=True, histtype="stepfilled", alpha=0.35, color="grey", label="locked test (in-distribution)")
            ext = sorted((pred / "within").glob(f"ext_*__PACEX2__s{seed}.pkl")) or sorted((pred / "within").glob(f"ext_*__PACEX2__s{seed}.csv.gz"))
            for f in ext:
                d = pd.read_pickle(f) if f.suffix == ".pkl" else pd.read_csv(f)
                if "novelty" in d:
                    ax.hist(d.novelty, bins=60, density=True, histtype="step", lw=1.6, label=f.name.split("__")[0].replace("ext_", ""))
            ax.set_xlabel("novelty of the e-mail w.r.t. training data"); ax.set_ylabel("density")
            ax.set_title("PACE-X v2.1 novelty: in-distribution vs out-of-era e-mails"); ax.legend(fontsize=8)
            F.save(fig, "hist_novelty")

    # gate weights of PACE-X v2.1 (expert weight vs novelty)
    mf = pred / "within" / f"within_pooled__PACEX2__s{seed}.meta.json"
    if mf.exists():
        g = json.loads(json.loads(mf.read_text()).get("gate", "{}"))
        ks = [k for k in g if f"{k}*novelty" in g]
        if ks:
            z = np.linspace(-2, 4, 50)
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for k in ks:
                ax.plot(z, g[k] + g[f"{k}*novelty"] * z, lw=2, label=k)
            ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("standardized novelty"); ax.set_ylabel("effective expert weight")
            ax.set_title("NCS gate: expert weight as a function of novelty"); ax.legend(fontsize=8)
            F.save(fig, "gate_weights")

    # DistilBERT training curves
    cur = sorted((ROOT / "experiments" / f"training_curves_{tag}").glob("*.json"))
    if cur:
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for f in cur:
            h = json.loads(f.read_text())
            steps, epochs = (h.get("steps", []), h.get("epochs", [])) if isinstance(h, dict) else ([], h)
            lab = f.stem.split("__")[0] + " " + f.stem.split("__")[1][:18]
            if steps:
                ax[0].plot([s["progress"] for s in steps], [s["train_loss"] for s in steps], lw=1.5, label=lab)
            if epochs and "val_logloss" in epochs[0]:
                ax[1].plot([e["epoch"] for e in epochs], [e["val_logloss"] for e in epochs], "o-", label=f"{lab} log-loss")
                ax[1].plot([e["epoch"] for e in epochs], [1 - e["val_acc"] for e in epochs], "s--", label=f"{lab} error")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("running training loss"); ax[0].set_title("(a) DistilBERT training loss"); ax[0].legend(fontsize=7)
        ax[1].set_xlabel("epoch"); ax[1].set_title("(b) Validation log-loss and error rate"); ax[1].legend(fontsize=7)
        F.save(fig, "training_curves_distilbert")
    else:
        F.skipped.append("training curves (no DistilBERT run)")

    # shift protocols: LOCO per held-out corpus, temporal, campaign hold-out
    lo = R[R.protocol == "loco"]
    if len(lo):
        base_m = [m for m in _models(lo.model) if m in NAME]
        h = lo[lo.model.isin(base_m)].pivot_table(index="fold", columns="model", values="f1")[base_m]
        h.index = [i.replace("loco__", "").replace("loco_", "") for i in h.index]
        tabs["loco"] = F.table(h.round(4), "loco_f1_per_corpus")
        fig, ax = plt.subplots(figsize=(14, 5))
        xx = np.arange(len(h)); wd = 0.85 / len(base_m)
        for i, m in enumerate(base_m):
            ax.bar(xx + i * wd, h[m], wd, color=COL.get(m), label=nm(m), edgecolor="black" if m.startswith("PACEX2") else None, linewidth=0.6)
        ax.set_xticks(xx + wd * (len(base_m) - 1) / 2); ax.set_xticklabels(h.index, rotation=20)
        ax.set_ylim(max(0, np.nanmin(h.values) - 0.05), 1); ax.set_ylabel("F1 on the held-out corpus")
        ax.set_title("Leave-one-corpus-out: F1 per held-out corpus")
        ax.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)   # below the axis: no bar is hidden
        F.save(fig, "bars_loco_per_corpus")
    rows = {}
    for p_, lab_ in [("loco", "LOCO mean"), ("temporal", "temporal"), ("campaign_holdout", "campaign hold-out")]:
        e = R[(R.protocol == p_) & R.model.isin(NAME)]
        if len(e):
            rows[lab_] = e.groupby("model").f1.mean()
            if p_ == "loco":
                rows["LOCO worst corpus"] = e.groupby("model").f1.min()
    if rows:
        sh = pd.DataFrame(rows).loc[lambda x: _models(x.index)]
        tabs["shift"] = F.table(sh.rename(index=nm).round(4), "shift_protocols")
        fig, ax = plt.subplots(figsize=(13, 4.8))
        xx = np.arange(sh.shape[1]); wd = 0.85 / len(sh)
        for i, m in enumerate(sh.index):
            ax.bar(xx + i * wd, sh.loc[m], wd, color=COL.get(m), label=nm(m), edgecolor="black" if m.startswith("PACEX2") else None, linewidth=0.6)
        ax.set_xticks(xx + wd * (len(sh) - 1) / 2); ax.set_xticklabels(sh.columns)
        ax.set_ylim(max(0, np.nanmin(sh.values) - 0.05), 1); ax.set_ylabel("F1"); ax.legend(ncol=4, fontsize=8)
        ax.set_title("Robustness under distribution shift")
        F.save(fig, "bars_shift_protocols")
    ab = Rall[Rall.model.str.startswith("PACEX2") & ~Rall.model.isin(["PACEX2_ID"])]
    el = ab[(ab.protocol == "loco") & (ab.model != "PACEX2")]
    if len(el):
        ab = ab[(ab.protocol != "loco") | (ab.seed == el.seed.mode().iloc[0])]
    if ab.model.nunique() > 2:
        lab_ab = {"PACEX2": "full PACE-X v2.1", "PACEX2_plus_CAP": "+ CAP", "PACEX2_wo_CBR": "w/o CBR", "PACEX2_wo_SCV": "w/o Cue-HGB expert",
                  "PACEX2_wo_EMB": "w/o embedding expert", "PACEX2_loco_stack": "LOCO-only gate", "PACEX2_random_stack": "random-OOF gate",
                  "PACEX2_novelty_maha": "Mahalanobis novelty", "PACEX2_mean_fusion": "mean fusion"}
        def abl_seed(proto):          # the seed on which the ablations were run (pre-registered: the first confirmatory seed)
            e = ab[(ab.protocol == proto) & (ab.model != "PACEX2")]
            return e.seed.mode().iloc[0] if len(e) else None
        sw, sf = abl_seed("within"), abl_seed("fused")
        t = pd.DataFrame({
            "grouped F1": ab[(ab.protocol == "within") & (ab.fold == "within_pooled") & (ab.seed == sw)].groupby("model").f1.mean(),
            "LOCO mean F1": ab[ab.protocol == "loco"].groupby("model").f1.mean(),
            "LOCO worst F1": ab[ab.protocol == "loco"].groupby("model").f1.min(),
            "FUSED modern FPR": ab[(ab.protocol == "fused") & (ab.fold == "modern_all") & (ab.seed == sf)].groupby("model").fpr.mean()})
        t = t.reindex([k for k in lab_ab if k in t.index]); t.index = [lab_ab[k] for k in t.index]
        tabs["ablation"] = F.table(t.round(4), "ablation")
        cols = [c for c in t.columns if t[c].notna().any()]
        fig, axs = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 4.8), sharey=True)
        for a, c in zip(np.atleast_1d(axs), cols):
            v = t[c]; ref = v.iloc[0]
            a.barh(v.index[::-1], v.values[::-1], color=["#D55E00" if i == len(v) - 1 else "#999999" for i in range(len(v))])
            a.axvline(ref, color="k", lw=0.8, ls="--"); a.set_title(c, fontsize=10)
            lo_, hi_ = np.nanmin(v.values), np.nanmax(v.values); pad = max(0.005, (hi_ - lo_) * 0.3)
            a.set_xlim(lo_ - pad, hi_ + pad)
        fig.suptitle("Ablation of PACE-X v2.1 (dashed line = full model)"); fig.tight_layout()
        F.save(fig, "ablation")

    # cost
    if "fit_s" in R:
        c = R[R.protocol == "within"].groupby("model")[["fit_s", "infer_ms_per_email"]].mean().loc[_models(R[R.protocol == "within"].model)]
        c.index = [nm(m) for m in c.index]
        tabs["cost"] = F.table(c.round(3), "computational_cost")
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
        ax[0].barh(c.index, c.fit_s, color="#0072B2"); ax[0].set_xscale("log"); ax[0].set_xlabel("training time (s, log)")
        ax[1].barh(c.index, c.infer_ms_per_email, color="#E69F00"); ax[1].set_xscale("log"); ax[1].set_xlabel("inference (ms per e-mail, log)")
        ax[0].set_title("(a) Training time"); ax[1].set_title("(b) Inference time (features included)")
        F.save(fig, "computational_cost")
    return tabs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="quick")
    ap.add_argument("--config", default=str(ROOT / "configs" / "project.yaml"))
    a = ap.parse_args()
    from src.utils import P, load_config
    proc = P(load_config(a.config), "processed")
    F = Fig(a.tag)
    data_figures(F, proc)
    result_figures(F, a.tag)
    print(f"{len(F.made)} figures:"); [print("  ", f.name) for f in F.made]
    if F.skipped:
        print("skipped:", F.skipped)


if __name__ == "__main__":
    main()
