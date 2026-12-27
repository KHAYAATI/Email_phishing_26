"""Phase O - scientific integrity report, completion report and LaTeX tables generated from CSV sources."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from src.utils import P, ROOT, load_json

TABLES = {  # csv name -> (caption, columns to keep, float format)
    "dataset_inventory": ("Dataset inventory (from data/manifests).", ["dataset", "rows_raw", "rows_valid", "n_pos", "n_neg", "single_class"], None),
    "usable_counts_waterfall": ("Usable e-mails after each audit step, per source and role.",
                                ["source", "role", "valid", "after_label_conflict", "after_mirror_exclusion", "after_dev_dedup",
                                 "usable", "usable_phishing_strict", "usable_malicious_any"], None),
    "results_external_tests": ("External validation (trained on the development pool only).",
                               ["fold", "model", "seed", "f1", "recall", "fpr", "roc_auc"], "%.3f"),
    "leakage_duplicate_audit": ("Leakage audit, levels 1--4.", None, "%.0f"),
    "leakage_artifact_probes": ("Artefact predictability probes (5-fold CV).", None, "%.3f"),
    "results_leakage_inflation": ("Leakage inflation: naive random vs. campaign-grouped locked split (mean over seeds).", None, "%.3f"),
    "results_main_within": ("Main comparison on the locked, campaign-grouped test set (mean and s.d. over seeds).",
                            ["model", "f1_mean", "f1_std", "mcc_mean", "roc_auc_mean", "pr_auc_mean", "fpr_mean", "ece_mean"], "%.3f"),
    "results_loco_summary": ("Leave-one-corpus-out F1 (mean and s.d. over seeds).", None, "%.3f"),
    "results_cross_corpus_degradation": ("Cross-corpus degradation (within minus LOCO F1).", None, "%.3f"),
    "results_temporal": ("Temporal evaluation.", ["model", "seed", "f1", "roc_auc", "fpr"], "%.3f"),
    "results_adversarial": ("Evasion (EV) transformations: flip rate and recall retention.", ["model", "transform", "flip_rate", "robustness_retention"], "%.3f"),
    "results_calibration": ("Calibration on the locked test set (seed 42).", None, "%.4f"),
    "results_ablation": ("Ablation study (F1 per configuration).", ["protocol", "model", "seed", "f1", "mcc", "fpr", "ece"], "%.3f"),
    "results_statistical_tests": ("Paired bootstrap and McNemar tests vs. PACE-X (Holm-adjusted).",
                                  ["protocol", "fold", "comparison", "delta_mean", "ci_low", "ci_high", "p_value", "p_holm", "mcnemar_p"], "%.4f"),
    "results_complexity": ("Computational cost (CPU).", None, "%.3g"),
    "results_daca": ("Controlled adaptation outcomes (DACA).", ["target", "budget", "strategy", "f1", "fpr", "reject_reasons"], "%.3f"),
}


def _latex(df: pd.DataFrame, caption: str, label: str, fmt) -> str:
    body = df.to_latex(index=False, float_format=(lambda x: fmt % x) if fmt else None, escape=True, longtable=False)
    return ("\\begin{table}[!t]\n\\centering\n\\scriptsize\n\\caption{" + caption + "}\n\\label{tab:" + label + "}\n"
            + "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{" + body + "}\n\\end{table}\n")


def write_reports(cfg):
    t = P(cfg, "tables")
    out_dir = (ROOT / "manuscript" / "tables") if not cfg["project"]["smoke"] else P(cfg, "reports") / "latex_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    made, missing = [], []
    for name, (cap, cols, fmt) in TABLES.items():
        src = (P(cfg, "manifests") / f"{name}.csv") if name == "dataset_inventory" else (t / f"{name}.csv")
        if not src.exists():
            missing.append(name); continue
        d = pd.read_csv(src)
        if cols:
            d = d[[c for c in cols if c in d.columns]]
        if len(d) > 40:
            d = d.head(40)
        (out_dir / f"{name}.tex").write_text(_latex(d, cap + (" SYNTHETIC SMOKE TEST - NOT RESULTS." if cfg["project"]["smoke"] else ""),
                                                    name, fmt), encoding="utf-8")
        made.append(name)
    st = load_json(P(cfg, "reports") / "integrity_status.json") if (P(cfg, "reports") / "integrity_status.json").exists() else {}
    figs = load_json(P(cfg, "reports") / "figure_status.json") if (P(cfg, "reports") / "figure_status.json").exists() else {}
    exps = st.get("experiments", {})
    lines = ["# Scientific integrity report", "",
             f"Generated: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}",
             f"Mode: {'SYNTHETIC SMOKE TEST - numbers are NOT scientific results' if cfg['project']['smoke'] else 'real data'}", "",
             "## Phases", ""]
    lines += [f"- {k}: {v['status']}" + (f" - {v['detail'][:300]}" if v.get("detail") else "") for k, v in sorted(st.get("phases", {}).items())]
    cnt = pd.Series([v["status"] for v in exps.values()]).value_counts().to_dict() if exps else {}
    lines += ["", "## Experiments", "", f"Counts: {cnt}", ""]
    lines += [f"- FAILED {k}: {v['detail'][-300:]}" for k, v in exps.items() if v["status"] == "FAILED"]
    lines += [f"- {v['status']} {k}: {v['detail']}" for k, v in exps.items() if v["status"] in ("PENDING", "SKIPPED_NOT_APPLICABLE")]
    lines += ["", "## Tables", "", f"Generated LaTeX tables: {', '.join(made) or 'none'}", f"Missing inputs: {', '.join(missing) or 'none'}",
              "", "## Figures", ""]
    lines += [f"- {k}: {v}" for k, v in figs.items()]
    lines += ["", "## Known limitations that no run can remove", "",
              "- Public corpora are old (1995-2022) and partly single-class; LOCO can only test on corpora with both classes.",
              "- Timestamps are sender-controlled metadata; temporal results are indicative only.",
              "- CAD seeks invariance on observational data; it does not identify causal mechanisms.",
              "- Multilingual transformations are PENDING (no offline MT model).",
              "- UASD thresholds are empirical validation estimates, not guarantees."]
    (P(cfg, "reports") / "integrity_report.md").write_text("\n".join(lines), encoding="utf-8")
    return made, missing
