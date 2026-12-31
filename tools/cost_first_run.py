#!/usr/bin/env python
"""Computational cost of a first execution (cost section and cost figure of the paper).

The runner (tools/run_v21.py) stores, for every model, the time of the fit on views that are already extracted
(``fit_s``) and the inference time per e-mail, feature extraction included (``infer_ms_per_email``). Sentence
embeddings are cached by content, so a model that is evaluated after the cache has been filled is timed with
embeddings that are read, not computed. This script derives from the stored rows the cost of a first execution,
in which nothing is read from a cache.

Inference, on the locked test set (fold ``within_pooled``):
  * models that use the shared views and were evaluated in the first job of the run: as recorded in that job;
  * PACE-X v2.1 and v2.1-ID, which were only evaluated with cached embeddings: shared feature extraction as
    recorded in the first job, plus the model's own prediction time. The latter is the recorded time minus the
    shared feature time of the job, in the jobs in which the baselines were fitted too (so that this time is known);
  * DistilBERT and PACE-X v1 do not use the cached views: mean of their fits.

Training, per fit:
  * model fit as recorded (mean of the fits);
  * feature extraction = fit of the extractors as recorded (``feature_fit_s``) + transformation of the training
    and validation messages, which the runner does not time, at the first-execution rate of the locked test set;
  * PACE-X v1 transforms its training messages inside its own fit and only needs the fitted extractors.

Usage:  python tools/cost_first_run.py --tag r1
Writes  results/tables/<tag>_table_cost_first_run.csv and results/figures/<tag>_cost_first_run.png
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHARED = ["mnb", "logreg", "linsvm", "tfidf_word", "gbm", "rf", "mlp", "emb_lr"]      # use the shared views
STACKED = ["PACEX2", "PACEX2_ID"]                                                      # use them too, evaluated later
ORDER = ["PACEX2", "PACEX2_ID", "PACEX_full", "transformer", "emb_lr", "linsvm", "logreg", "tfidf_word", "mlp", "gbm",
         "rf", "mnb"]
NAME = {"PACEX2": "PACE-X v2.1", "PACEX2_ID": "PACE-X v2.1-ID", "PACEX_full": "PACE-X v1", "transformer": "DistilBERT",
        "emb_lr": "MiniLM+LR", "linsvm": "Linear SVM", "logreg": "Log. reg.", "tfidf_word": "TF-IDF LR", "mlp": "MLP",
        "gbm": "LightGBM", "rf": "Random forest", "mnb": "Multin. NB"}


def within_jobs(log: Path) -> list[dict]:
    """Jobs of the grouped-split protocol in the run log: seed, sizes and the models fitted in the job."""
    out = []
    for ln in open(log, encoding="utf-8", errors="replace"):
        m = re.match(r"\[\d\d:\d\d:\d\d\] within \S+ s(\d+): train (\d+) val (\d+) tests \[.*\] -> \[(.*)\]", ln)
        if m:
            out.append({"seed": int(m.group(1)), "train": int(m.group(2)), "val": int(m.group(3)),
                        "models": re.findall(r"'([^']+)'", m.group(4))})
    return out


def cost(results: Path, log: Path, fold: str = "within_pooled") -> tuple[pd.DataFrame, dict]:
    R = pd.read_csv(results, low_memory=False)
    W = R[R.protocol == "within"]
    P = W[W.fold == fold].pivot(index="model", columns="seed", values="infer_ms_per_email")
    J = within_jobs(log)
    first = J[0]                                                 # first job of the run: nothing is cached yet
    assert set(SHARED) <= set(first["models"]), "the first job of the log does not contain the baselines"
    s0 = first["seed"]
    # a baseline's own prediction time is negligible, so the fastest baseline gives the shared feature time of a job
    feat_first = float(P.loc[SHARED, s0].min())
    both = [j["seed"] for j in J[1:] if set(SHARED) <= set(j["models"]) and set(STACKED) <= set(j["models"])]
    feat_cached = {s: float(P.loc[SHARED, s].min()) for s in both}
    assert both and all(feat_first > v for v in feat_cached.values()), "no first-execution record of feature extraction"
    fit = W.groupby(["model", "seed"]).fit_s.first().groupby("model").mean()
    ext_fit = float(W.groupby("seed").feature_fit_s.max().mean())
    n_tv = float(np.mean(list({j["seed"]: j["train"] + j["val"] for j in J}.values())))
    transform = n_tv * feat_first / 1000.0
    rows = []
    for m in ORDER:
        if m in SHARED:
            own, inf, basis, feat_s = float(P.loc[m, s0]) - feat_first, float(P.loc[m, s0]), "recorded in the first job", ext_fit + transform
        elif m in STACKED:
            own = float(np.mean([P.loc[m, s] - feat_cached[s] for s in both]))
            inf, basis, feat_s = feat_first + own, "feature extraction of the first job + own prediction time", ext_fit + transform
        else:
            own, inf, basis = np.nan, float(P.loc[m].mean()), "mean of the fits (no cached views)"
            feat_s = 0.0 if m == "transformer" else ext_fit
        rows.append({"model": NAME[m], "key": m, "fit_s": float(fit[m]), "feature_extraction_s": feat_s,
                     "train_from_raw_s": float(fit[m]) + feat_s, "infer_first_ms": inf,
                     "feature_ms": feat_first if m in SHARED + STACKED else np.nan, "own_ms": own, "infer_basis": basis})
    info = {"first_seed": s0, "feature_ms_first": feat_first, "feature_ms_cached": feat_cached, "extractor_fit_s": ext_fit,
            "train_val_messages": n_tv, "transform_s": transform, "test_messages": int(W[W.fold == fold].n.iloc[0])}
    return pd.DataFrame(rows), info


def draw(T: pd.DataFrame, path) -> "object":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    focal, other, guide = "#1f5fa8", "#6B6B6B", "#D9D9D9"
    rc = {"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7.3, "ytick.labelsize": 7.3,
          "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
          "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"}
    with plt.rc_context(rc):
        fig, (a, b) = plt.subplots(1, 2, figsize=(5.6, 2.3), sharey=True, layout="constrained",
                                   gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.04})
        y = np.arange(len(T))
        col = [focal if k == "PACEX2" else other for k in T.key]
        # (a) training time per fit: model fit on extracted views, and from raw text
        for x in (1, 10, 100, 1000):
            a.axvline(x, color=guide, lw=0.6, zorder=0)
        for yi, (_, r) in zip(y, T.iterrows()):
            c = col[yi]
            if r.train_from_raw_s > r.fit_s:
                a.plot([r.fit_s, r.train_from_raw_s], [yi, yi], color=c, lw=0.7, zorder=1)
            a.plot(r.fit_s, yi, "o", ms=4.2, mfc=c, mec=c, zorder=3)
            same = not r.train_from_raw_s > r.fit_s          # the recorded fit already starts from raw text
            a.plot(r.train_from_raw_s, yi, "D", ms=7.4 if same else 4.6, mfc="none" if same else "white", mec="#222222", mew=0.9, zorder=4 if same else 2)
            if r.key in ("PACEX2", "transformer"):
                a.annotate(f"{r.train_from_raw_s:,.0f} s", (r.train_from_raw_s, yi), xytext=(9 if same else 6, 0), textcoords="offset points",
                           va="center", ha="left", fontsize=8, color="#222222")
        a.set_xscale("log"); a.set_xlim(0.6, 9000)
        a.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000])); a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        a.set_xlabel("Training time per fit (s, log scale)")
        a.set_yticks(y); a.set_yticklabels(T.model); a.tick_params(axis="y", length=0); a.set_ylim(len(T) - 0.4, -0.6)
        a.legend([Line2D([], [], ls="", marker="o", ms=4.2, mfc=other, mec=other), Line2D([], [], ls="", marker="D", ms=4.6, mfc="white", mec="#222222", mew=0.9)],
                 ["model fit", "from raw text"], loc="upper left", borderaxespad=0.2, handletextpad=0.3, labelspacing=0.35,
                 frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
        # (b) inference time per e-mail on the locked test set, feature extraction included
        for x in (2, 4, 6):
            b.axvline(x, color=guide, lw=0.6, zorder=0)
        b.barh(y, T.infer_first_ms, height=0.62, color=col, edgecolor="none", zorder=2)
        for yi, (_, r) in zip(y, T.iterrows()):
            if r.key in ("PACEX2", "transformer"):
                b.annotate(f"{r.infer_first_ms:.1f} ms", (r.infer_first_ms, yi), xytext=(4, 0), textcoords="offset points",
                           va="center", ha="left", fontsize=8, color="#222222")
        b.set_xlim(0, 8); b.set_xticks([0, 2, 4, 6, 8]); b.tick_params(axis="y", length=0)
        b.set_xlabel("Inference time per e-mail (ms)")
        for ax, letter in ((a, "a"), (b, "b")):
            ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
        fig.savefig(path)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--no_figure", action="store_true")
    a = ap.parse_args(argv)
    T, info = cost(ROOT / "results" / "tables" / f"{a.tag}_results.csv", ROOT / "logs" / f"{a.tag}_run.log")
    out = ROOT / "results" / "tables" / f"{a.tag}_table_cost_first_run.csv"
    T.round(3).to_csv(out, index=False)
    print(T.round(3).to_string(index=False))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()})
    if not a.no_figure:
        import matplotlib.pyplot as plt
        f = ROOT / "results" / "figures" / f"{a.tag}_cost_first_run.png"
        plt.close(draw(T, f)); print("wrote", out.name, "and", f.name)
    return T, info


if __name__ == "__main__":
    main()
