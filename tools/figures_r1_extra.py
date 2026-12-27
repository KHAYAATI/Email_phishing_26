#!/usr/bin/env python
"""Two additional figures of revision R1, drawn from the stored per-message predictions (no retraining).

  fig_confusion_threat_class.png   decisions at the pooled 0.5 threshold by true class (legitimate, spam, phishing,
                                   advance-fee fraud) for PACE-X v2.1 and DistilBERT, on the campaign-grouped locked
                                   test (three seeds) and on the temporal split (seed 3407)
  fig_phishing_roc_pr.png          phishing against legitimate mail: ROC curve (logarithmic false-positive axis) and
                                   precision-recall curve on the locked test, and ROC curve on the leave-one-threat-
                                   corpus-out fold that holds out the Nazario phishing corpus

Tables written beside them (results/tables/posthoc/):
  confusion_by_threat_class.csv    the counts behind the first figure, per seed
  phishing_curves_summary.csv      PR-AUC and recall at false-positive rates of 1% and 0.1% recomputed from the curves;
                                   they equal the values of per_threat_class_metrics_per_seed.csv

Usage:  python tools/figures_r1_extra.py --pred predictions_r1 --out results_r1
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

SEEDS = (3407, 777, 1234)
CLASSES = [("legitimate", "Legitimate"), ("spam", "Spam"), ("phishing", "Phishing"), ("advance_fee_fraud", "Advance-fee fraud")]
CM_MODELS = [("PACEX2", "PACE-X v2.1"), ("transformer", "DistilBERT")]
CM_TESTS = [("within", "within_pooled", SEEDS, "Locked test"), ("temporal", "temporal", (3407,), "Temporal split")]
# same colours and dash patterns as the risk-coverage figure
CURVE_MODELS = [("PACEX2", "PACE-X v2.1", "#c2185b", "-", 1.8), ("transformer", "DistilBERT", "#1f5fa8", "--", 1.1),
                ("linsvm", "Linear SVM", "#6a3d9a", ":", 1.1), ("logreg", "Logistic regression", "#b8860b", "-.", 1.1)]
FPR_GRID = np.logspace(-4, 0, 400)
REC_GRID = np.linspace(0.0, 1.0, 401)
MIN_N = 20        # a class with fewer test messages is not summarised (same rule as per_threat_class_metrics.csv)


def load(pred, proto, fold, model, seed):
    base = Path(pred) / proto / f"{fold}__{model}__s{seed}"
    for ext, rd in ((".pkl", pd.read_pickle), (".csv.gz", pd.read_csv)):
        f = base.with_name(base.name + ext)
        if f.exists():
            return rd(f)
    return None


# ------------------------------------------------------------------------------------------- A. decisions by class
def confusion_counts(pred) -> pd.DataFrame:
    """One row per test set, model, seed and true class: messages, and messages flagged at the 0.5 threshold."""
    rows = []
    for proto, fold, seeds, title in CM_TESTS:
        for model, name in CM_MODELS:
            for s in seeds:
                d = load(pred, proto, fold, model, s)
                if d is None:
                    continue
                cls = np.where(d.y.values == 0, "legitimate", d.semantic_class.values)
                flag = d.p.values >= 0.5
                for c, _ in CLASSES:
                    m = cls == c
                    if m.sum():
                        rows.append({"test_set": title, "model": name, "seed": s, "true_class": c,
                                     "n": int(m.sum()), "flagged": int(flag[m].sum())})
    return pd.DataFrame(rows)


def _ink(rgba):
    """Black or white, whichever contrasts more with the cell colour (WCAG relative luminance)."""
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "white" if (1.05 / (lum + 0.05)) > ((lum + 0.05) / 0.05) else "black"


def draw_confusion(counts: pd.DataFrame):
    """Four matrices: rows = true class, columns = decision; counts summed over the seeds, colour = share of the row."""
    tot = counts.groupby(["test_set", "model", "true_class"], sort=False)[["n", "flagged"]].sum().reset_index()
    panels = [(t[3], m[1]) for t in CM_TESTS for m in CM_MODELS]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.55), gridspec_kw={"wspace": 0.12})
    im = None
    for k, (ax, (test, model)) in enumerate(zip(axs, panels)):
        g = tot[(tot.test_set == test) & (tot.model == model)].set_index("true_class")
        mat = np.full((len(CLASSES), 2), np.nan)
        for i, (c, _) in enumerate(CLASSES):
            if c in g.index and g.loc[c, "n"] < MIN_N:
                ax.text(0.5, i, f"n = {int(g.loc[c, 'n'])}, not shown", ha="center", va="center", fontsize=7, color="#6B6B6B")
            elif c in g.index:
                n, f = g.loc[c, "n"], g.loc[c, "flagged"]
                mat[i] = [(n - f) / n, f / n]
                for j, v in enumerate((n - f, f)):
                    share = mat[i, j]
                    ax.text(j, i, f"{int(v):,}\n{100 * share:.1f}%", ha="center", va="center", fontsize=7,
                            color=_ink(plt.get_cmap("Blues")(share)), linespacing=1.15)
            else:
                ax.text(0.5, i, "not in this test set", ha="center", va="center", fontsize=7, color="#6B6B6B")
        im = ax.imshow(np.ma.masked_invalid(mat) * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Passed", "Flagged"])
        ax.set_yticks(range(len(CLASSES)))
        ax.set_yticklabels([n for _, n in CLASSES] if k == 0 else [])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(model, loc="center", fontsize=9, pad=4)
    axs[0].set_ylabel("True class")
    cb = fig.colorbar(im, ax=list(axs), fraction=0.018, pad=0.015, ticks=[0, 50, 100])
    cb.set_label("Share of the true class (%)", fontsize=8); cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_visible(False)
    top, bottom = axs[0].get_position().y1, axs[0].get_position().y0
    for k, (_, _, seeds, title) in enumerate(CM_TESTS):       # one header and one axis title per pair of panels
        x0, x1 = axs[2 * k].get_position().x0, axs[2 * k + 1].get_position().x1
        fig.text((x0 + x1) / 2, top + 0.115, title + (", three seeds" if len(seeds) > 1 else ", seed 3407"), ha="center", va="bottom", fontsize=9, fontweight="bold")
        fig.text((x0 + x1) / 2, bottom - 0.105, "Decision at the 0.5 threshold", ha="center", va="top", fontsize=9)
    return fig


# ------------------------------------------------------------------------------------- B. phishing against legitimate
def tpr_at_fpr(y, p, target):
    """Same definition as tools/posthoc_revision_r1.py."""
    neg, pos = np.sort(p[y == 0]), p[y == 1]
    k = int(np.floor(target * len(neg)))
    thr = neg[len(neg) - k - 1] if k < len(neg) else -np.inf
    return float((pos > thr).mean())


def phishing_view(d):
    k = (d.y.values == 0) | ((d.y.values == 1) & (d.semantic_class.values == "phishing"))
    return d.y.values[k], d.p.values[k]


def phishing_curves(pred):
    """ROC and PR curves of the phishing-versus-legitimate view, per model and seed, on common grids."""
    sets = [("locked", "within", "within_pooled", SEEDS), ("loto_nazario", "loto", "loto__Nazario", (3407,))]
    curves, rows = {}, []
    for key, proto, fold, seeds in sets:
        for model, name, *_ in CURVE_MODELS:
            roc, prc = [], []
            for s in seeds:
                d = load(pred, proto, fold, model, s)
                if d is None:
                    continue
                y, p = phishing_view(d)
                fpr, tpr, _ = roc_curve(y, p)
                roc.append(np.interp(FPR_GRID, fpr, tpr))
                pr, rc, _ = precision_recall_curve(y, p)
                prc.append(np.interp(REC_GRID, rc[::-1], pr[::-1]))
                rows.append({"test_set": key, "model": name, "seed": s, "n_phishing": int(y.sum()), "n_legitimate": int((y == 0).sum()),
                             "pr_auc": average_precision_score(y, p), "recall_at_fpr_1pct": tpr_at_fpr(y, p, 0.01),
                             "recall_at_fpr_0.1pct": tpr_at_fpr(y, p, 0.001)})
            if roc:
                curves[(key, model)] = (np.array(roc), np.array(prc))
    return curves, pd.DataFrame(rows)


def draw_curves(curves, summary: pd.DataFrame):
    n = summary.groupby("test_set")[["n_phishing", "n_legitimate"]].first()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw={"wspace": 0.36})
    spec = [("locked", 0, "Locked test, ROC"), ("locked", 1, "Locked test, precision-recall"), ("loto_nazario", 0, "Unseen phishing corpus, ROC")]
    for k, (ax, (key, which, title)) in enumerate(zip(axs, spec)):
        x = FPR_GRID if which == 0 else REC_GRID
        for model, name, col, ls, lw in CURVE_MODELS:
            if (key, model) not in curves:
                continue
            c = curves[(key, model)][which]
            if which == 0:                    # no ROC point exists below one legitimate message
                c = np.where(FPR_GRID[None, :] < 1.0 / n.loc[key, "n_legitimate"], np.nan, c)
            if len(c) > 1:                    # spread over the training seeds
                ax.fill_between(x, c.min(0), c.max(0), color=col, alpha=0.18, lw=0)
            ax.plot(x, c.mean(0), ls, color=col, lw=lw, label=name, zorder=3 if model == "PACEX2" else 2)
        if which == 0:
            ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(0, 1.02)
            ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); ax.set_xticklabels(["0.01%", "0.1%", "1%", "10%", "100%"])
            for v in (1e-3, 1e-2):            # the two operating points fixed in advance
                ax.axvline(v, color="#9a9a9a", lw=0.6, ls=(0, (1, 2)), zorder=1)
            ax.set_xlabel("False-positive rate (log scale)")
            ax.set_ylabel("Phishing recall" if k == 0 else "")
        else:
            ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
            ax.set_xlabel("Phishing recall"); ax.set_ylabel("Precision")
        ax.set_title(title, loc="left", fontsize=8)
        tx, ty, ha, va = {0: (0.97, 0.05, "right", "bottom"), 1: (0.04, 0.05, "left", "bottom"), 2: (0.05, 0.96, "left", "top")}[k]
        ax.text(tx, ty, f"{n.loc[key, 'n_phishing']:,} phishing\n{n.loc[key, 'n_legitimate']:,} legitimate",
                transform=ax.transAxes, ha=ha, va=va, fontsize=7, color="#6B6B6B", linespacing=1.2)   # placed in an empty corner
        ax.text(-0.2, 1.05, "abc"[k], transform=ax.transAxes, fontweight="bold", fontsize=10)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4, handlelength=2.6, columnspacing=1.6)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions_r1"); ap.add_argument("--out", default="results_r1")
    a = ap.parse_args()
    figdir, tabdir = Path(a.out) / "figures", Path(a.out) / "tables" / "posthoc"
    figdir.mkdir(parents=True, exist_ok=True); tabdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "legend.frameon": False})
    counts = confusion_counts(a.pred); counts.to_csv(tabdir / "confusion_by_threat_class.csv", index=False)
    fig = draw_confusion(counts); fig.savefig(figdir / "fig_confusion_threat_class.png"); plt.close(fig)
    curves, summary = phishing_curves(a.pred); summary.round(4).to_csv(tabdir / "phishing_curves_summary.csv", index=False)
    fig = draw_curves(curves, summary); fig.savefig(figdir / "fig_phishing_roc_pr.png"); plt.close(fig)
    print(counts.groupby(["test_set", "model", "true_class"], sort=False)[["n", "flagged"]].sum())
    print(summary.groupby(["test_set", "model"], sort=False)[["pr_auc", "recall_at_fpr_1pct", "recall_at_fpr_0.1pct"]].mean().round(3))


if __name__ == "__main__":
    main()
