"""Phase N - publication figures (vector PDF + 300-dpi PNG). Every data figure is drawn ONLY from files written by
experiments; when an input file is missing the figure is reported as PENDING instead of being drawn with made-up
numbers. Figures 1-3 are schematic diagrams (no numbers)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from src.utils import P  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "figure.dpi": 100})
INK, MUTED, ACCENT, ACCENT2, WARN = "#1f2933", "#7b8794", "#2f6f9f", "#c26d3a", "#b83232"
SEQ = "Blues"


def _save(fig, cfg, name):
    out = P(cfg, "figures")
    fig.savefig(out / f"{name}.pdf"); fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    return name


def _box(ax, x, y, w, h, text, fc="#eef3f8", ec=ACCENT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.3, color=INK, linespacing=1.15)


def _arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=0.9))


# ------------------------------------------------------------------------------------------ schematics
def fig_architecture(cfg):
    fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.85)
    B = lambda x, y, w, h, t, hot=False: (_box(ax, x, y, w, h, t, fc="#f8efe8" if hot else "#eef3f8",  # noqa: E731
                                                ec=ACCENT2 if hot else ACCENT))
    B(0.05, 1.9, 1.05, 0.9, "E-mail\nmessage")
    views = ["Text", "Structure", "URL", "Metadata"]
    for i, v in enumerate(views):
        B(1.45, 3.75 - i * 0.82, 1.15, 0.62, v + "\nview")
        _arrow(ax, (1.1, 2.35), (1.45, 4.06 - i * 0.82))
    B(1.45, 0.15, 1.15, 0.62, "PGI graph\n(inductive)", True)
    _arrow(ax, (1.1, 2.1), (1.45, 0.46))
    B(3.0, 2.7, 1.6, 1.25, "CAD\nevidence Z_e /\nnuisance Z_n\nclass-cond.\nadversary", True)
    B(3.0, 1.75, 1.6, 0.7, "CEC\nMP consistency", True)
    B(3.0, 0.15, 1.6, 1.3, "Per-view experts\n(text, structure,\nURL, metadata,\ngraph) -> logits")
    for i in range(4):
        _arrow(ax, (2.6, 4.06 - i * 0.82), (3.0, 3.3 if i < 2 else 1.0))
    _arrow(ax, (2.6, 0.46), (3.0, 0.6)); _arrow(ax, (3.8, 2.45), (3.8, 2.7))
    B(5.0, 1.45, 1.6, 1.7, "RGEF\nreliability gate\nr_v: availability,\nentropy,\ndisagreement, OOD", True)
    _arrow(ax, (4.6, 3.3), (5.0, 2.6)); _arrow(ax, (4.6, 0.8), (5.0, 1.9))
    B(6.95, 1.75, 1.45, 1.1, "UASD\ntemperature +\nuncertainty +\nabstention", True)
    _arrow(ax, (6.6, 2.3), (6.95, 2.3))
    B(8.75, 1.75, 1.2, 1.1, "phishing |\nlegitimate |\nabstain")
    _arrow(ax, (8.4, 2.3), (8.75, 2.3))
    B(6.95, 0.15, 1.45, 1.1, "DACA\ndrift monitors +\nsafety-gated\nadaptation", True)
    _arrow(ax, (7.67, 1.25), (7.67, 1.75))
    ax.text(0.05, 4.82, "blue: standard components    orange: PACE-X components", fontsize=6.5, color=MUTED, va="top")
    return _save(fig, cfg, "fig01_pacex_architecture")


def fig_pipeline(cfg):
    steps = ["Acquisition\n& hashing", "Provenance\nengine", "Leakage audit\nL1-L6", "Group-aware\nsplits + lock",
             "Baselines", "PACE-X\ncomponents", "Shift / adversarial\n/ prevalence", "Ablation &\nstatistics", "Figures, tables\n& manuscript"]
    fig, ax = plt.subplots(figsize=(7.2, 1.5)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    w = 0.098
    for i, s in enumerate(steps):
        _box(ax, 0.005 + i * 0.111, 0.25, w, 0.5, s)
        if i:
            _arrow(ax, (0.005 + (i - 1) * 0.111 + w, 0.5), (0.005 + i * 0.111, 0.5))
    return _save(fig, cfg, "fig03_research_pipeline")


def fig_provenance(cfg):
    path = P(cfg, "manifests") / "dataset_provenance_graph.json"
    if not path.exists():
        return None
    g = json.loads(path.read_text(encoding="utf-8"))
    corp = [n for n in g["nodes"] if n["type"] == "corpus"]
    fig, ax = plt.subplots(figsize=(7.2, 3.0)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    _box(ax, 0.36, 0.80, 0.28, 0.14, "Zenodo 10.5281/zenodo.8339691\n(CC BY 4.0)")
    _box(ax, 0.70, 0.80, 0.28, 0.14, "HF it4lia cleaned release\n(derived; not independent)", fc="#f4f4f4", ec=MUTED)
    _arrow(ax, (0.64, 0.87), (0.70, 0.87))
    k = max(1, len(corp)); w = min(0.11, 0.95 / k)
    for i, n in enumerate(corp):
        x = 0.02 + i * (0.96 / k)
        fc = "#fbeaea" if n.get("single_class") else "#eef3f8"
        _box(ax, x, 0.30, w * 0.95, 0.2, n["id"] + ("\n(single class)" if n.get("single_class") else ""), fc=fc)
        _arrow(ax, (0.5, 0.80), (x + w / 2, 0.50))
    for e in g["edges"]:
        if e["relation"].startswith("derived_from"):
            ax.text(0.5, 0.12, f"documented derivation: {e['from']} → {e['to']}", ha="center", fontsize=7, color=ACCENT2)
    return _save(fig, cfg, "fig02_dataset_provenance")


# ------------------------------------------------------------------------------------------ data figures
def fig_dataset(cfg):
    inv = P(cfg, "manifests") / "dataset_inventory.csv"
    if not inv.exists():
        return []
    d = pd.read_csv(inv)
    d = d[d["status"] == "OK"]
    # several files per dataset (e.g. Hugging Face train/test splits) -> one bar per dataset
    d = d.groupby("dataset", as_index=False)[["rows_valid", "n_pos", "n_neg"]].sum()
    names = []
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.barh(d["dataset"], d["rows_valid"], color=ACCENT); ax.set_xscale("log"); ax.set_xlabel("valid e-mails (log)")
    names.append(_save(fig, cfg, "fig04_dataset_sizes"))
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.barh(d["dataset"], d["n_neg"], color=ACCENT, label="legitimate")
    ax.barh(d["dataset"], d["n_pos"], left=d["n_neg"], color=ACCENT2, label="phishing")
    ax.set_xlabel("e-mails"); ax.legend(frameon=False)
    names.append(_save(fig, cfg, "fig05_class_distribution_bar"))
    fig, ax = plt.subplots(figsize=(2.8, 2.8))
    ax.pie([d["n_neg"].sum(), d["n_pos"].sum()], labels=["legitimate", "phishing"], colors=[ACCENT, ACCENT2],
           autopct="%1.1f%%", wedgeprops={"linewidth": 1, "edgecolor": "white"})
    names.append(_save(fig, cfg, "fig06_class_distribution_pie"))
    integ = P(cfg, "manifests") / "dataset_integrity_report.csv"
    if integ.exists():
        q = pd.read_csv(integ).groupby("dataset").mean(numeric_only=True)
        cols = [c for c in q.columns if c.startswith("missing_")]
        fig, ax = plt.subplots(figsize=(3.6, 2.8))
        im = ax.imshow(q[cols].values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(cols)), [c.replace("missing_", "") for c in cols], rotation=45, ha="right")
        ax.set_yticks(range(len(q)), q.index); fig.colorbar(im, ax=ax, label="missing fraction")
        names.append(_save(fig, cfg, "fig07_missing_value_heatmap"))
    return names


def _heat(cfg, M: pd.DataFrame, name, label, fmt="{:.0f}", cmap=SEQ, vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    im = ax.imshow(M.values.astype(float), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=45, ha="right"); ax.set_yticks(range(M.shape[0]), M.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if v == v:
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5,
                        color="white" if (vmax and v > 0.6 * vmax) else INK)
    fig.colorbar(im, ax=ax, label=label)
    return _save(fig, cfg, name)


def fig_leakage(cfg):
    names = []
    c = P(cfg, "tables") / "leakage_cross_corpus_contamination.csv"
    if c.exists():
        M = pd.read_csv(c, index_col=0)
        names.append(_heat(cfg, M, "fig08_duplicate_overlap_matrix", "shared duplicate / near-duplicate links",
                           vmax=max(1, M.values.max())))
        S = M.copy().astype(float)
        inv = pd.read_csv(P(cfg, "manifests") / "dataset_inventory.csv")
        sizes = inv[inv["status"] == "OK"].groupby("dataset")["rows_valid"].sum()
        audited = P(cfg, "processed") / "emails_audit_full.pkl"
        if audited.exists():   # contamination rows are per source id (e.g. hf_puyang_seven:CEAS-08)
            sizes = pd.read_pickle(audited).groupby("source").size()
        for a in S.index:
            for b in S.columns:
                S.loc[a, b] = 1.0 if a == b else M.loc[a, b] / max(1, min(sizes.get(a, 1), sizes.get(b, 1)))
        names.append(_heat(cfg, S, "fig09_dataset_similarity_heatmap", "normalised overlap", fmt="{:.2f}", vmin=0, vmax=1))
    a = P(cfg, "tables") / "leakage_artifact_probes.csv"
    if a.exists():
        d = pd.read_csv(a)
        d = d[d["probe"].str.startswith("source")]
        if not d.empty:
            fig, ax = plt.subplots(figsize=(3.5, 2.2))
            ax.barh(d["probe"], d["balanced_accuracy"], color=WARN)
            ax.axvline(d["chance"].iloc[0], color=MUTED, ls="--", lw=1, label="chance")
            ax.set_xlim(0, 1); ax.set_xlabel("balanced accuracy (5-fold CV)"); ax.legend(frameon=False)
            names.append(_save(fig, cfg, "fig10_source_prediction"))
    return names


def fig_curves(cfg, protocol="within", models=None):
    """ROC, PR, calibration/reliability and confusion matrices from saved predictions (seed 42)."""
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

    d = P(cfg, "predictions") / protocol
    files = sorted(d.glob("*__s42.pkl")) if d.exists() else []
    if models:
        files = [f for f in files if any(f"__{m}__" in f.name for m in models)]
    if not files:
        return []
    names = []
    fig1, a1 = plt.subplots(figsize=(3.4, 3)); fig2, a2 = plt.subplots(figsize=(3.4, 3)); fig3, a3 = plt.subplots(figsize=(3.4, 3))
    for f in files[:8]:
        pr = pd.read_pickle(f); lab = f.name.rsplit("__", 2)[1]
        if pr["y"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(pr["y"], pr["p"]); a1.plot(fpr, tpr, lw=1.2, label=lab)
        pp, rr, _ = precision_recall_curve(pr["y"], pr["p"]); a2.plot(rr, pp, lw=1.2, label=lab)
        fp_, mp_ = calibration_curve(pr["y"], pr["p"], n_bins=10, strategy="quantile"); a3.plot(mp_, fp_, marker="o", ms=2.5, lw=1, label=lab)
    a1.plot([0, 1], [0, 1], color=MUTED, ls=":"); a1.set_xlabel("FPR"); a1.set_ylabel("TPR"); a1.legend(frameon=False, fontsize=6)
    a2.set_xlabel("recall"); a2.set_ylabel("precision"); a2.legend(frameon=False, fontsize=6)
    a3.plot([0, 1], [0, 1], color=MUTED, ls=":"); a3.set_xlabel("mean predicted probability"); a3.set_ylabel("observed phishing rate")
    a3.legend(frameon=False, fontsize=6)
    names += [_save(fig1, cfg, f"fig11_roc_{protocol}"), _save(fig2, cfg, f"fig12_pr_{protocol}"),
              _save(fig3, cfg, f"fig16_calibration_{protocol}")]
    # reliability diagram (with counts) for the first PACE-X file, else first file
    pick = next((f for f in files if "PACEX" in f.name), files[0])
    pr = pd.read_pickle(pick)
    bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(pr["p"], bins) - 1, 0, 9)
    acc = [pr["y"][idx == b].mean() if (idx == b).any() else np.nan for b in range(10)]
    cnt = [(idx == b).sum() for b in range(10)]
    fig, ax = plt.subplots(figsize=(3.4, 3)); ax.bar(bins[:-1] + 0.05, acc, width=0.09, color=ACCENT, label="observed")
    ax.plot([0, 1], [0, 1], color=MUTED, ls=":"); ax.set_xlabel("confidence bin"); ax.set_ylabel("phishing rate")
    ax2 = ax.twinx(); ax2.plot(bins[:-1] + 0.05, cnt, color=ACCENT2, lw=1, marker=".", label="count"); ax2.set_ylabel("count")
    names.append(_save(fig, cfg, f"fig17_reliability_{protocol}"))
    # confusion matrices (up to 4 models)
    sel = files[:4]
    fig, axes = plt.subplots(1, len(sel), figsize=(1.9 * len(sel), 2))
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, sel):
        pr = pd.read_pickle(f)
        cm = confusion_matrix(pr["y"], (pr["p"] >= 0.5).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap=SEQ); ax.set_title(f.name.rsplit("__", 2)[1][:18], fontsize=7)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
        ax.set_xticks([0, 1], ["L", "P"]); ax.set_yticks([0, 1], ["L", "P"])
    names.append(_save(fig, cfg, f"fig13_confusion_{protocol}"))
    return names


def fig_from_tables(cfg):
    t = P(cfg, "tables"); names = []
    f = t / "results_cross_corpus.csv"
    if f.exists():
        d = pd.read_csv(f)
        if "fold" in d and d["fold"].str.startswith("s2s").any():
            s = d[d["fold"].str.startswith("s2s")].copy()
            s[["tr", "te"]] = s["fold"].str.replace("s2s::", "").str.split("->", expand=True)
            best = s.groupby(["tr", "te"])["f1"].mean().unstack()
            names.append(_heat(cfg, best, "fig14_cross_corpus_heatmap", "F1 (mean over models/seeds)", fmt="{:.2f}", vmin=0, vmax=1))
        elif "fold" in d and d["fold"].str.startswith("loco").any():
            lo = d[d["fold"].str.startswith("loco")].copy(); lo["held_out"] = lo["fold"].str.replace("loco::", "")
            H = lo.groupby(["model", "held_out"])["f1"].mean().unstack()
            names.append(_heat(cfg, H.round(3), "fig14_cross_corpus_heatmap", "F1 on the held-out corpus (LOCO)", fmt="{:.2f}", vmin=0.5, vmax=1))
    f = t / "results_temporal.csv"
    if f.exists():
        d = pd.read_csv(f); fig, ax = plt.subplots(figsize=(3.4, 2.4))
        g = d.groupby("model")["f1"].agg(["mean", "std"]).sort_values("mean")
        ax.barh(g.index, g["mean"], xerr=g["std"], color=ACCENT); ax.set_xlabel("F1 (later period)")
        names.append(_save(fig, cfg, "fig15_temporal_performance"))
    f = t / "results_selective.csv"
    if f.exists():
        d = pd.read_csv(f); fig, ax = plt.subplots(figsize=(3.4, 2.6))
        for m, g in d.groupby("model"):
            ax.plot(g["coverage"], g["selective_risk"], lw=1.2, label=m)
        ax.set_xlabel("coverage"); ax.set_ylabel("selective risk"); ax.legend(frameon=False, fontsize=6)
        names.append(_save(fig, cfg, "fig18_risk_coverage"))
    f = t / "results_consistency.csv"
    if f.exists():
        d = pd.read_csv(f); d = d[d["family"] != "SEM"]
        fig, ax = plt.subplots(figsize=(3.6, 2.6))
        for m, g in d.groupby("model"):
            ax.plot(g["transform"], g["flip_rate"], marker="o", ms=3, lw=1, label=m)
        ax.set_ylabel("prediction flip rate"); ax.tick_params(axis="x", rotation=45); ax.legend(frameon=False, fontsize=6)
        names.append(_save(fig, cfg, "fig19_counterfactual_consistency"))
        e = d[d["family"] == "EV"]
        if not e.empty:
            fig, ax = plt.subplots(figsize=(3.6, 2.6))
            for m, g in e.groupby("model"):
                ax.plot(g["transform"], g["robustness_retention"], marker="s", ms=3, lw=1, label=m)
            ax.set_ylabel("recall retention"); ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=6)
            names.append(_save(fig, cfg, "fig20_adversarial_robustness"))
    f = t / "results_ablation.csv"
    if f.exists():
        d = pd.read_csv(f); g = d.groupby("model")["f1"].agg(["mean", "std"]).sort_values("mean")
        fig, ax = plt.subplots(figsize=(3.8, 0.22 * len(g) + 0.8))
        ax.barh(g.index, g["mean"], xerr=g["std"], color=[ACCENT2 if "full" in i else ACCENT for i in g.index])
        ax.set_xlabel("F1 (mean ± sd over seeds)")
        names.append(_save(fig, cfg, "fig21_ablation"))
    f = t / "results_complexity.csv"
    if f.exists():
        d = pd.read_csv(f).groupby("model")[["fit_s", "infer_ms_per_email"]].mean().sort_values("fit_s")
        fig, ax = plt.subplots(figsize=(3.4, 0.22 * len(d) + 0.8)); ax.barh(d.index, d["fit_s"], color=ACCENT); ax.set_xscale("log"); ax.set_xlabel("training time (s, log)")
        names.append(_save(fig, cfg, "fig22_training_time"))
        fig, ax = plt.subplots(figsize=(3.4, 0.22 * len(d) + 0.8)); ax.barh(d.index, d["infer_ms_per_email"], color=ACCENT2); ax.set_xlabel("inference latency (ms / e-mail)")
        names.append(_save(fig, cfg, "fig23_inference_latency"))
    f = t / "results_main_ci.csv"
    if f.exists():
        d = pd.read_csv(f).sort_values("f1")
        fig, ax = plt.subplots(figsize=(3.6, 0.22 * len(d) + 0.8))
        ax.errorbar(d["f1"], d["model"], xerr=[d["f1"] - d["f1_ci_low"], d["f1_ci_high"] - d["f1"]], fmt="o", ms=3, color=ACCENT, capsize=2)
        ax.set_xlabel("F1 with 95% bootstrap CI (locked test, seed 42)")
        names.append(_save(fig, cfg, "fig24_confidence_intervals"))
    f = t / "results_feature_importance.csv"
    if f.exists():
        d = pd.read_csv(f).head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(3.6, 3.6)); ax.barh(d["feature"], d["weight"], color=[ACCENT2 if w > 0 else ACCENT for w in d["weight"]])
        ax.set_xlabel("logistic weight (+ phishing / − legitimate)")
        names.append(_save(fig, cfg, "fig25_feature_importance"))
    return names


# ------------------------------------------------------------------------------------------ v1.2 additional figures
def fig_training_curves(cfg):
    d = P(cfg, "experiments") / "training_curves"
    files = sorted(d.glob("*.json")) if d.exists() else []
    if not files:
        return []
    cad = [json.loads(f.read_text()) for f in files if "PACEX_full_CAD__" in f.name and f.name.startswith("within")]
    mlp = [json.loads(f.read_text()) for f in files if "__mlp__" in f.name and f.name.startswith("within")]
    cols = [ACCENT, ACCENT2, "#5b8c5a", "#8a6bb0", WARN]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for k, c in enumerate(sorted(cad, key=lambda c: c["seed"])):
        ep = np.arange(1, len(c["val_logloss"]) + 1)
        axes[0].plot(ep, c["val_logloss"], color=cols[k % 5], lw=1.3, label=f"validation, seed {c['seed']}")
        if c.get("train_logloss") and c["train_logloss"][0] is not None:
            axes[0].plot(ep, c["train_logloss"], color=cols[k % 5], lw=1, ls="--", label=f"training, seed {c['seed']}")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("log-loss"); axes[0].set_title("PACE-X CAD encoder", fontsize=8)
    axes[0].legend(frameon=False, fontsize=5.5)
    for k, c in enumerate(sorted(mlp, key=lambda c: c["seed"])):
        axes[1].plot(np.arange(1, len(c["train_loss"]) + 1), c["train_loss"], color=cols[k % 5], lw=1.2, label=f"seed {c['seed']}")
        if c.get("val_accuracy"):
            axes[2].plot(np.arange(1, len(c["val_accuracy"]) + 1), c["val_accuracy"], color=cols[k % 5], lw=1.2, label=f"seed {c['seed']}")
    axes[1].set_xlabel("iteration"); axes[1].set_ylabel("training loss"); axes[1].set_title("MLP baseline: loss", fontsize=8)
    axes[1].legend(frameon=False, fontsize=6)
    axes[2].set_xlabel("iteration"); axes[2].set_ylabel("validation accuracy"); axes[2].set_title("MLP baseline: early-stopping split", fontsize=8)
    axes[2].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    return [_save(fig, cfg, "fig26_training_curves")]


def _usable_frame(cfg):
    f = P(cfg, "processed") / "emails_audited.pkl"
    if not f.exists():
        return None
    return pd.read_pickle(f)


def fig_histograms_and_pies(cfg):
    d = _usable_frame(cfg)
    if d is None:
        return []
    names = []
    L = d["body_text"].astype(str).str.len().clip(lower=1)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    bins = np.logspace(0, np.log10(max(10, L.max())), 50)
    for lab, col, nm in ((0, ACCENT, "legitimate"), (1, ACCENT2, "malicious")):
        axes[0].hist(L[d.label == lab], bins=bins, alpha=0.6, color=col, label=nm)
    axes[0].set_xscale("log"); axes[0].set_xlabel("body length (characters, log)"); axes[0].set_ylabel("e-mails"); axes[0].legend(frameon=False)
    nurl = d["url_list"].astype(str).str.split().str.len().fillna(0)
    for lab, col, nm in ((0, ACCENT, "legitimate"), (1, ACCENT2, "malicious")):
        axes[1].hist(nurl[d.label == lab].clip(upper=30), bins=31, alpha=0.6, color=col, label=nm)
    axes[1].set_xlabel("URLs per e-mail (capped at 30)"); axes[1].set_ylabel("e-mails"); axes[1].set_yscale("log"); axes[1].legend(frameon=False)
    names.append(_save(fig, cfg, "fig27_length_url_histograms"))
    # pies: semantic classes and per-source composition
    sc = d["semantic_class"].value_counts()
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    pal = [ACCENT, ACCENT2, WARN, MUTED, "#5b8c5a", "#8a6bb0"]
    ax.pie(sc.values, labels=sc.index, colors=pal[:len(sc)], autopct="%1.1f%%", wedgeprops={"linewidth": 1, "edgecolor": "white"}, textprops={"fontsize": 7})
    names.append(_save(fig, cfg, "fig28a_semantic_class_pie"))
    srcs = d.groupby("source")["label"].agg(["sum", "size"])
    srcs = srcs[srcs["size"] > 0]
    k = len(srcs); cols = min(6, k); rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.25 * cols, 1.45 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, r) in zip(axes, srcs.iterrows()):
        ax.pie([r["size"] - r["sum"], r["sum"]], colors=[ACCENT, ACCENT2], wedgeprops={"linewidth": 0.6, "edgecolor": "white"})
        ax.set_title(f"{name}\n(n={int(r['size']):,})", fontsize=6)
    for ax in axes[k:]:
        ax.axis("off")
    names.append(_save(fig, cfg, "fig28b_per_source_pies"))
    return names


def fig_matrices(cfg):
    names, t = [], P(cfg, "tables")
    parts = [pd.read_csv(t / f) for f in ("results_baselines_all.csv", "results_pacex_all.csv") if (t / f).exists()]
    if parts:
        a = pd.concat(parts)
        M = a.groupby(["model", "protocol"])["f1"].mean().unstack()
        if not M.empty:
            lo_ = float(np.floor((np.nanmin(M.values) - 0.01) * 20) / 20)
            names.append(_heat(cfg, M.round(3), "fig29_model_protocol_f1_matrix", "F1 (mean over folds/seeds)", fmt="{:.3f}",
                               vmin=max(0.0, lo_), vmax=1))
    d = P(cfg, "predictions") / "within"
    files = sorted(d.glob("*PACEX_full__s42.pkl")) if d.exists() else []
    if files:
        pr = pd.read_pickle(files[0])
        ex = [c for c in pr.columns if c.startswith("e_")]
        if len(ex) > 1:
            C = pr[ex].corr(); C.index = C.columns = [c[2:] for c in ex]
            names.append(_heat(cfg, C.round(2), "fig30_expert_correlation_matrix", "Pearson r of expert logits", fmt="{:.2f}", cmap="RdBu_r", vmin=-1, vmax=1))
        gw = [c for c in pr.columns if c.startswith("g_")]
        if gw:
            rows = {}
            for prot in ("within", "loco", "temporal", "campaign_holdout"):
                dd = P(cfg, "predictions") / prot
                fs = sorted(dd.glob("*PACEX_full__s42.pkl")) if dd.exists() else []
                if fs:
                    rows[prot] = pd.concat([pd.read_pickle(f)[gw].mean() for f in fs], axis=1).mean(axis=1)
            G = pd.DataFrame(rows).T; G.columns = [c[2:] for c in G.columns]
            names.append(_heat(cfg, G.round(2), "fig31_gate_weight_matrix", "mean RGEF gate weight", fmt="{:.2f}", vmin=0, vmax=1))
    return names


MANDATORY = ["fig01_pacex_architecture", "fig02_dataset_provenance", "fig03_research_pipeline", "fig04_dataset_sizes",
             "fig05_class_distribution_bar", "fig06_class_distribution_pie", "fig07_missing_value_heatmap",
             "fig08_duplicate_overlap_matrix", "fig09_dataset_similarity_heatmap", "fig10_source_prediction",
             "fig11_roc_within", "fig12_pr_within", "fig13_confusion_within", "fig14_cross_corpus_heatmap",
             "fig15_temporal_performance", "fig16_calibration_within", "fig17_reliability_within", "fig18_risk_coverage",
             "fig19_counterfactual_consistency", "fig20_adversarial_robustness", "fig21_ablation", "fig22_training_time",
             "fig23_inference_latency", "fig24_confidence_intervals", "fig25_feature_importance",
             "fig26_training_curves", "fig27_length_url_histograms", "fig28a_semantic_class_pie", "fig28b_per_source_pies",
             "fig29_model_protocol_f1_matrix", "fig30_expert_correlation_matrix", "fig31_gate_weight_matrix"]


def make_all(cfg) -> dict:
    made = [fig_architecture(cfg), fig_pipeline(cfg), fig_provenance(cfg)]
    made += fig_dataset(cfg) + fig_leakage(cfg) + fig_curves(cfg, "within") + fig_from_tables(cfg)
    for fn in (fig_training_curves, fig_histograms_and_pies, fig_matrices):
        try:
            made += fn(cfg)
        except Exception as exc:  # noqa: BLE001  a figure failure is reported, never fatal for the others
            print(f"[figures] {fn.__name__} failed: {exc}")
    made = {m for m in made if m}
    return {f: ("DONE" if f in made else "PENDING (input results not available)") for f in MANDATORY}
