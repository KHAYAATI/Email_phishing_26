"""PHISHGUARD-X / PACE-X - single entry point for all feasible phases.

    python run_all.py --config configs/project.yaml                 # everything (resumable)
    python run_all.py --config configs/project.yaml --phases D E    # selected phases
    python run_all.py --smoke                                       # SYNTHETIC pipeline test -> smoke_run/

Phases: A literature | B discovery | C download+provenance | D leakage audit | E EDA | F baselines |
        G PACE-X components | H full PACE-X | I cross-corpus/temporal | J adversarial | K uncertainty |
        L ablation | M statistics | N figures | O report+manuscript tables
Every phase updates results/reports/integrity_status.json; failures are recorded, never hidden.
"""
from __future__ import annotations

import argparse
import sys
import traceback

import numpy as np
import pandas as pd

from src.utils import P, dump_json, environment_report, get_logger, load_config, status_tracker

PHASES = list("ABCDEFGHIJKLMNO")


# ------------------------------------------------------------------------------------------------ helpers
def require_audit(cfg):
    """Training gate: no model is trained before the complete leakage audit (phase D) has run on the current data."""
    import json
    marker = P(cfg, "reports") / "audit_complete.json"
    harm = P(cfg, "processed") / "emails_harmonised.pkl"
    if not marker.exists() or not (P(cfg, "processed") / "emails_audited.pkl").exists():
        raise RuntimeError("Leakage audit not executed: run phase D before any training phase.")
    m = json.loads(marker.read_text(encoding="utf-8"))
    if harm.exists() and harm.stat().st_mtime > m["harmonised_mtime"] + 1:
        raise RuntimeError("Harmonised data changed after the last audit: re-run phase D.")
    return m


def _usable(cfg):
    require_audit(cfg)
    from src.leakage.policy import task_view
    from src.provenance.engine import to_numpy_backed
    return task_view(to_numpy_backed(pd.read_pickle(P(cfg, "processed") / "emails_audited.pkl")), cfg)


def _data(cfg):
    """Development pool only (train / validation / locked test / LOCO)."""
    d = _usable(cfg)
    return d[d["role"] == "development"].reset_index(drop=True)


def _with_external(cfg):
    """Development rows first (same positions as _data) followed by every external test set."""
    d = _usable(cfg)
    dev = d[d["role"] == "development"]
    ext = d[d["role"].str.startswith("external_test")]
    return pd.concat([dev, ext], ignore_index=True), len(dev)


def external_folds(cfg, seeds):
    from src.preprocessing.splits import within_corpus
    df_all, n_dev = _with_external(cfg)
    dev = df_all.iloc[:n_dev]
    folds = []
    for s in seeds:
        w = within_corpus(dev, cfg, s)
        for g, sub in df_all.iloc[n_dev:].groupby("source_group"):
            if len(sub) == 0:
                continue
            folds.append({"name": f"external::{g}", "train_idx": w["train_idx"], "val_idx": w["val_idx"],
                          "test_idx": sub.index.values, "meta": {"seed": s, "external": g, "role": sub["role"].iloc[0],
                                                                 "single_class_test": bool(sub.label.nunique() < 2)}})
    return df_all, folds


def _comps():
    from src.models.pacex import Components as C
    full = ("text", "url", "meta", "graph")
    return {
        "full": C(), "text_only": C(modalities=("text",)), "url_only": C(modalities=("url",), cad=False),
        "meta_only": C(modalities=("meta",), cad=False), "graph_only": C(modalities=("graph",), cad=False),
        "text+url": C(modalities=("text", "url")), "text+meta": C(modalities=("text", "meta")),
        "text+graph": C(modalities=("text", "graph")), "all_modalities": C(modalities=full),
        "wo_PGI": C(modalities=("text", "url", "meta")), "wo_CAD": C(cad=False), "wo_CEC": C(cec=False),
        "wo_RGEF": C(gate="late"), "wo_UASD": C(uasd=False),
        "adv_marginal": C(adversary="marginal"), "adv_none": C(adversary="none"),
        "gate_early": C(gate="early"), "gate_fixed": C(gate="fixed"), "gate_availability": C(gate="availability"),
    }


def _protocol_folds(cfg, df, protocol, seeds):
    from src.preprocessing import splits as S
    S.configure(cfg)
    S.SKIPPED.clear()
    folds = []
    for s in seeds:
        if protocol == "within":
            folds.append(S.within_corpus(df, cfg, s))
        elif protocol == "naive_random":
            folds.append(S.random_split(df, cfg, s))
        elif protocol == "loco":
            folds += S.leave_one_corpus_out(df, cfg, s)
        elif protocol == "s2s":
            folds += S.source_to_source(df, cfg, s)
        elif protocol == "temporal":
            folds += S.temporal(df, cfg, s)
        elif protocol == "campaign_holdout":
            folds += S.campaign_holdout(df, cfg, s)
    st = status_tracker(cfg)
    for sk in S.SKIPPED:
        st.update("experiments", f"{protocol}|{sk['fold']}|s{sk['seed']}", "SKIPPED_NOT_APPLICABLE", sk["reason"])
    return folds


# ------------------------------------------------------------------------------------------------ phases
def phase_A(cfg, log):
    from src.literature.build import build
    counts, n = build(P(cfg, "tables"))
    log.info("literature matrix: %s ; %d citable entries in references.bib", counts, n)


def phase_B(cfg, log):
    if cfg["project"]["smoke"]:
        log.info("smoke mode: discovery skipped (synthetic fixture)"); return
    from src.acquisition.download import discover_zenodo
    meta = discover_zenodo(cfg)
    dump_json(meta, P(cfg, "manifests") / "zenodo_record_metadata.json")
    log.info("Zenodo record %s: %d files", meta["record"], len(meta["files"]))


def phase_C(cfg, log):
    from src.provenance.engine import build
    if cfg["project"]["smoke"]:
        # realistic fixture: same layout / columns / label encodings as the 6 real sources, artificial content
        from src.acquisition.fixture_realistic import make_realistic
        make_realistic(P(cfg, "raw"))
        build(cfg); return
    from src.acquisition.sources import acquire_all
    recs = acquire_all(cfg)
    for r in recs:
        if r["status"] not in ("OK",) and not r["status"].startswith("OK"):
            status_tracker(cfg).update("experiments", f"acquire|{r['name']}", "PENDING" if r["status"] == "PENDING" else "FAILED", r["detail"])
    build(cfg)


def phase_D(cfg, log):
    """Complete leakage audit (L1-L6) + role policy + usable counts. Gate for every training phase."""
    import time as _t
    from src.leakage.audit import run_audit
    from src.leakage.policy import apply_policy
    from src.provenance.engine import load_harmonised
    audited, rep = run_audit(cfg, load_harmonised(cfg))
    usable, wf = apply_policy(cfg, audited)
    audited_sources = sorted(audited["source"].unique())
    del audited
    import gc; gc.collect()
    usable.to_pickle(P(cfg, "processed") / "emails_audited.pkl")
    dump_json({"time_utc": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime()),
               "harmonised_mtime": (P(cfg, "processed") / "emails_harmonised.pkl").stat().st_mtime,
               "sources": audited_sources, "n_usable": len(usable),
               "SLCI_all_development": rep["L6_artifacts"]["source_label_confound"]["SLCI"]},
              P(cfg, "reports") / "audit_complete.json")
    log.info("SLCI = %.3f ; usable e-mails = %d", rep["L6_artifacts"]["source_label_confound"]["SLCI"], len(usable))


def phase_E(cfg, log):
    from src.graphs.pgi import graph_summary
    df = _data(cfg)
    g = _usable(cfg).groupby(["role", "source"]).agg(n=("label", "size"), phishing_rate=("label", "mean"),
                                 median_body_chars=("body_text", lambda s: s.str.len().median()),
                                 url_rate=("url_list", lambda s: s.str.len().gt(0).mean()),
                                 campaigns=("campaign_id", "nunique"))
    g.to_csv(P(cfg, "tables") / "eda_per_source.csv")
    dump_json(graph_summary(df), P(cfg, "reports") / "provenance_graph_summary.json")


def phase_F(cfg, log):
    from src.evaluation.experiments import run_baselines, save_fold_index, write_table
    df = _data(cfg); seeds = cfg["project"]["seeds"]; rt = cfg["runtime"]
    ps = rt.get("protocol_seeds") or {}
    plan = {"within": seeds, "naive_random": ps.get("naive_random", seeds), "loco": rt["loco_seeds"], "s2s": rt["s2s_seeds"],
            "temporal": ps.get("temporal", seeds), "campaign_holdout": ps.get("campaign_holdout", seeds)}
    allrows = []
    for prot, sd in plan.items():
        folds = _protocol_folds(cfg, df, prot, sd)
        if not folds:
            status_tracker(cfg).update("experiments", f"{prot}|baselines", "SKIPPED_NOT_APPLICABLE",
                                       "protocol not applicable to these data (e.g. no reliable timestamps)")
            continue
        save_fold_index(cfg, prot, folds)
        allrows.append(run_baselines(cfg, df, prot, folds))
    df_all, efolds = external_folds(cfg, seeds)
    if efolds:
        save_fold_index(cfg, "external", efolds)
        allrows.append(run_baselines(cfg, df_all, "external", efolds))
    else:
        status_tracker(cfg).update("experiments", "external|baselines", "PENDING", "no usable external test set")
    res = pd.concat(allrows, ignore_index=True)
    write_table(res, cfg, "results_baselines_all")
    _deep_baselines(cfg, df, log)


def _deep_baselines(cfg, df, log):
    st = status_tracker(cfg)
    if not cfg["runtime"].get("run_deep"):
        return
    try:
        from src.models import deep_torch as D
        if not D.TORCH:
            raise ImportError
    except ImportError:
        st.update("experiments", "deep_baselines", "PENDING", "PyTorch not installed: pip install torch"); return
    from src.evaluation.experiments import _pred_path, _save
    from src.evaluation.metrics import all_metrics
    from src.features.multiview import text_of
    rows = []
    for fold in _protocol_folds(cfg, df, "within", cfg["project"]["seeds"]) + _protocol_folds(cfg, df, "loco", [42]):
        s = fold["meta"]["seed"]
        tr, va, te = (df.iloc[fold[k]] for k in ("train_idx", "val_idx", "test_idx"))
        prot = "within" if fold["name"].startswith("within") else "loco"
        for kind in cfg["models"]["deep_baselines"]:
            path = _pred_path(cfg, prot, fold["name"], kind, s)
            if not path.exists():
                m = D.train_textnet(kind, text_of(tr).tolist(), tr["label"].values, text_of(va).tolist(), va["label"].values, s,
                                    cfg["project"]["device"])
                _save(path, te, D.predict_textnet(m, text_of(te).tolist(), cfg["project"]["device"]))
            pr = pd.read_pickle(path)
            rows.append({"protocol": prot, "fold": fold["name"], "model": kind, "seed": s, **all_metrics(pr.y.values, pr.p.values)})
        if cfg["runtime"].get("run_transformers"):
            for name in cfg["models"]["transformers"]:
                path = _pred_path(cfg, prot, fold["name"], name, s)
                if not path.exists():
                    m = D.finetune_transformer(name, text_of(tr).tolist(), tr["label"].values, text_of(va).tolist(),
                                               va["label"].values, s, cfg["project"]["device"],
                                               cfg["models"]["transformer_epochs"], cfg["models"]["transformer_batch"],
                                               cfg["models"]["transformer_max_len"])
                    _save(path, te, D.predict_transformer(m, text_of(te).tolist(), cfg["project"]["device"]))
                pr = pd.read_pickle(path)
                rows.append({"protocol": prot, "fold": fold["name"], "model": name, "seed": s, **all_metrics(pr.y.values, pr.p.values)})
    if not cfg["runtime"].get("run_transformers"):
        st.update("experiments", "transformer_baselines", "PENDING", "set runtime.run_transformers: true (CPU: hours)")
    pd.DataFrame(rows).to_csv(P(cfg, "tables") / "results_deep_baselines.csv", index=False)


def phase_G(cfg, log):
    """Component diagnostics: how much source information remains in CAD's evidence space (H_B)."""
    from src.counterfactual.cad import CAD, source_probe
    from src.features.multiview import MultiView
    df = _data(cfg); rows = []
    p = cfg["pacex"]["cad"]
    for s in cfg["runtime"]["ablation_seeds"]:
        from src.preprocessing.splits import within_corpus
        f = within_corpus(df, cfg, s)
        from src.evaluation.experiments import _cap
        f["train_idx"] = _cap(f["train_idx"], df, cfg.get("runtime", {}).get("max_train_rows"), s)
        tr, va, te = (df.iloc[f[k]] for k in ("train_idx", "val_idx", "test_idx"))
        mv = MultiView(cfg).fit(tr)
        X = lambda d: np.hstack([mv.transform(d)[k][0] for k in ("text", "struct", "url", "meta")])  # noqa: E731
        Xtr, Xva, Xte = X(tr), X(va), X(te)
        codes = {k: i for i, k in enumerate(sorted(df.source.unique()))}
        s_tr, s_te = tr.source.map(codes).values, te.source.map(codes).values
        base_probe = source_probe(Xtr, s_tr, tr.label.values, Xte, s_te, te.label.values)
        rows.append({"seed": s, "representation": "input_features", **base_probe})
        for adv in ("none", "marginal", "conditional"):
            m = CAD(hidden=p["hidden"], epochs=p["epochs"], lr=p["lr"], batch=p["batch"], adversary=adv,
                    lambda_adv=0.0 if adv == "none" else p["lambda_adv"], lambda_cec=0.0, seed=s)
            m.fit(Xtr, tr.label.values, pd.Series(s_tr).astype("category").cat.codes.values, X_val=Xva, y_val=va.label.values)
            pr = source_probe(m.evidence(Xtr), s_tr, tr.label.values, m.evidence(Xte), s_te, te.label.values)
            from src.evaluation.metrics import all_metrics
            rows.append({"seed": s, "representation": f"CAD_Ze_adv={adv}", **pr,
                         "task_f1": all_metrics(te.label.values, m.predict_proba(Xte))["f1"]})
    pd.DataFrame(rows).to_csv(P(cfg, "tables") / "results_cad_source_probe.csv", index=False)


def phase_H(cfg, log):
    from src.evaluation.experiments import run_pacex, write_table
    df = _data(cfg); seeds = cfg["project"]["seeds"]; rt = cfg["runtime"]; comps = {"full": _comps()["full"]}
    ps = rt.get("protocol_seeds") or {}
    rows = []
    for prot, sd in {"within": seeds, "naive_random": ps.get("naive_random", seeds), "loco": rt["loco_seeds"],
                     "temporal": ps.get("temporal", seeds), "campaign_holdout": ps.get("campaign_holdout", seeds)}.items():
        folds = _protocol_folds(cfg, df, prot, sd)
        if folds:
            rows.append(run_pacex(cfg, df, prot, folds, comps)[0])
    df_all, efolds = external_folds(cfg, seeds)
    if efolds:
        rows.append(run_pacex(cfg, df_all, "external", efolds, comps)[0])
    write_table(pd.concat(rows, ignore_index=True), cfg, "results_pacex_all")


def _combined(cfg):
    t = P(cfg, "tables")
    parts = [pd.read_csv(t / f) for f in ("results_baselines_all.csv", "results_pacex_all.csv", "results_deep_baselines.csv")
             if (t / f).exists()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def phase_I(cfg, log):
    from src.evaluation.experiments import write_table
    allr = _combined(cfg)
    if allr.empty:
        raise RuntimeError("no results: run F and H first")
    keys = ["f1", "mcc", "roc_auc", "pr_auc", "fpr", "fnr", "balanced_accuracy", "brier", "ece"]
    main = allr[allr.protocol == "within"].groupby("model")[keys].agg(["mean", "std"])
    main.columns = [f"{a}_{b}" for a, b in main.columns]; main.reset_index().to_csv(P(cfg, "tables") / "results_main_within.csv", index=False)
    cc = allr[allr.protocol.isin(["loco", "s2s"])]
    write_table(cc, cfg, "results_cross_corpus")
    if not cc.empty:
        lo = cc[cc.protocol == "loco"].groupby(["fold", "model"])["f1"].agg(["mean", "std"]).reset_index()
        lo.to_csv(P(cfg, "tables") / "results_loco_summary.csv", index=False)
        w = allr[allr.protocol == "within"].groupby("model")["f1"].mean()
        l_ = cc[cc.protocol == "loco"].groupby("model")["f1"].mean()
        pd.DataFrame({"within_f1": w, "loco_f1": l_, "degradation": w - l_}).dropna().reset_index() \
            .to_csv(P(cfg, "tables") / "results_cross_corpus_degradation.csv", index=False)
    write_table(allr[allr.protocol == "external"], cfg, "results_external_tests")
    write_table(allr[allr.protocol == "temporal"], cfg, "results_temporal")
    write_table(allr[allr.protocol == "campaign_holdout"], cfg, "results_campaign_holdout")
    # RQ1 leakage inflation
    inf = allr[allr.protocol.isin(["naive_random", "within"])].groupby(["model", "protocol"])[["f1", "roc_auc", "mcc"]].mean().unstack()
    if ("f1", "naive_random") in inf and ("f1", "within") in inf:
        out = pd.DataFrame({"f1_naive_random": inf[("f1", "naive_random")], "f1_grouped_locked": inf[("f1", "within")],
                            "auc_naive_random": inf[("roc_auc", "naive_random")], "auc_grouped_locked": inf[("roc_auc", "within")]})
        out["f1_inflation"] = out.f1_naive_random - out.f1_grouped_locked
        out.reset_index().to_csv(P(cfg, "tables") / "results_leakage_inflation.csv", index=False)
    comp = allr.groupby("model")[["fit_s", "infer_ms_per_email", "n_params", "peak_mem_mb"]].mean().reset_index()
    write_table(comp, cfg, "results_complexity")


def _seed42_model(cfg, df, tag, protocol="within"):
    from src.models.pacex import PACEX
    from src.preprocessing.splits import within_corpus
    f = within_corpus(df, cfg, 42)
    from src.evaluation.experiments import _cap
    f["train_idx"] = _cap(f["train_idx"], df, cfg.get("runtime", {}).get("max_train_rows"), 42)
    tr = df.iloc[f["train_idx"]]
    codes = pd.Series(tr.source.values).astype("category").cat.codes.values
    return PACEX(cfg, _comps()[tag], 42).fit(tr, df.iloc[f["val_idx"]], codes), f


class _BaselineAdapter:
    """Lets consistency_eval call a baseline like a PACE-X model."""

    def __init__(self, cfg, tr, name="logreg"):
        from src.features.multiview import MultiView
        from src.models.baselines import Baseline
        self.mv = MultiView(cfg).fit(tr)
        self.m = Baseline(name, 42).fit(tr, self.mv.transform(tr), tr.label.values)

    def predict(self, d):
        return {"p_phishing": self.m.predict_proba(d, self.mv.transform(d))}


def phase_J(cfg, log):
    from src.evaluation.experiments import consistency_eval
    df = _data(cfg); rows = []
    for tag in ("full", "wo_CEC"):
        m, f = _seed42_model(cfg, df, tag)
        r = consistency_eval(cfg, m, df.iloc[f["test_idx"]], 42); r["model"] = "PACEX_" + tag; rows.append(r)
    from src.preprocessing.splits import within_corpus
    from src.evaluation.experiments import _cap
    f = within_corpus(df, cfg, 42)
    f["train_idx"] = _cap(f["train_idx"], df, cfg.get("runtime", {}).get("max_train_rows"), 42)
    r = consistency_eval(cfg, _BaselineAdapter(cfg, df.iloc[f["train_idx"]]), df.iloc[f["test_idx"]], 42)
    r["model"] = "logreg"; rows.append(r)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(P(cfg, "tables") / "results_consistency.csv", index=False)
    out[out.family == "EV"].to_csv(P(cfg, "tables") / "results_adversarial.csv", index=False)


def phase_K(cfg, log):
    from src.evaluation.experiments import daca_eval, prevalence_eval
    from src.uncertainty.uasd import risk_coverage
    df = _data(cfg); t = P(cfg, "tables"); pdir = P(cfg, "predictions")
    rc_rows, cal_rows, prev_rows = [], [], []
    for f in sorted((pdir / "within").glob("*__s42.pkl")):
        pr = pd.read_pickle(f); name = f.name.rsplit("__", 2)[1]
        U = pr["uncertainty"].values if "uncertainty" in pr and name.startswith("PACEX") else -np.abs(pr["p"].values - 0.5)
        rc = risk_coverage(pr.y.values, pr.p.values, U)
        rc_rows += [{"model": name, "coverage": c, "selective_risk": r, "AURC": rc["AURC"]} for c, r in zip(rc["coverage"], rc["selective_risk"])]
        from src.evaluation.metrics import all_metrics
        m = all_metrics(pr.y.values, pr.p.values)
        cal_rows.append({"model": name, "ece": m["ece"], "brier": m["brier"], "log_loss": m["log_loss"]})
        pv = prevalence_eval(pr.y.values, pr.p.values, cfg["evaluation"]["prevalence_grid"]); pv["model"] = name
        prev_rows.append(pv)
    pd.DataFrame(rc_rows).to_csv(t / "results_selective.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(t / "results_calibration.csv", index=False)
    if prev_rows:
        pd.concat(prev_rows).to_csv(t / "results_prevalence.csv", index=False)
    # DACA on LOCO targets (seed 42)
    from src.evaluation.experiments import run_pacex
    folds = _protocol_folds(cfg, df, "loco", [42])[: cfg["runtime"].get("daca_max_folds", 99)]
    _, models = run_pacex(cfg, df, "loco_daca", folds, {"full": _comps()["full"]}, keep_models=True)
    rows = []
    for (fname, tag, s), (m, fold) in models.items():
        r = daca_eval(cfg, m, fold, df, s); r["target"] = fname; rows.append(r)
    if rows:
        pd.concat(rows).to_csv(t / "results_daca.csv", index=False)
    else:
        status_tracker(cfg).update("experiments", "daca", "SKIPPED_NOT_APPLICABLE", "no LOCO fold available")


def phase_L(cfg, log):
    from src.evaluation.experiments import run_pacex, write_table
    df = _data(cfg); rows = []
    comps = _comps()
    sel = cfg["runtime"].get("ablation_configs")
    if sel:   # explicit subset (logged); the full list is used when not set
        comps = {k: v for k, v in comps.items() if k in sel}
        log.info("ablation restricted to %s", list(comps))
    for prot in cfg["runtime"].get("ablation_protocols", ["within"]):
        folds = _protocol_folds(cfg, df, prot, cfg["runtime"]["ablation_seeds"])
        rows.append(run_pacex(cfg, df, prot, folds, comps)[0])
    write_table(pd.concat(rows, ignore_index=True), cfg, "results_ablation")


def phase_M(cfg, log):
    from src.evaluation.metrics import all_metrics, bootstrap_ci, holm, mcnemar, paired_bootstrap, wilcoxon_over_runs
    t = P(cfg, "tables"); pdir = P(cfg, "predictions"); B = cfg["evaluation"]["bootstrap"]
    rows, ci_rows, pvals = [], [], {}
    ref = "PACEX_full"
    for prot in ("within", "loco"):
        d = pdir / prot
        if not d.exists():
            continue
        files = sorted(d.glob("*__s42.pkl"))
        byfold = {}
        for f in files:
            fold, model, _ = f.name.rsplit("__", 2)
            byfold.setdefault(fold, {})[model] = f
        for fold, mods in byfold.items():
            if ref not in mods:
                continue
            a = pd.read_pickle(mods[ref])
            for name, f in mods.items():
                b = pd.read_pickle(f)
                if prot == "within":
                    lo, hi = bootstrap_ci(b.y.values, b.p.values, "f1", B)
                    ci_rows.append({"model": name, "f1": all_metrics(b.y.values, b.p.values)["f1"], "f1_ci_low": lo, "f1_ci_high": hi})
                if name == ref or len(a) != len(b) or not (a.uid.values == b.uid.values).all():
                    continue
                pb = paired_bootstrap(a.y.values, a.p.values, b.p.values, "f1", B)
                mc = mcnemar(a.y.values, a.p.values, b.p.values)
                key = f"{prot}|{fold}|{name}"
                pvals[key] = pb["p_value"]
                rows.append({"protocol": prot, "fold": fold, "comparison": f"{ref} vs {name}", **pb,
                             "mcnemar_p": mc["p_value"]})
    adj = holm(pvals)
    st = pd.DataFrame(rows)
    if not st.empty:
        st["p_holm"] = [adj[f"{r.protocol}|{r.fold}|{r.comparison.split(' vs ')[1]}"] for r in st.itertuples()]
    st.to_csv(t / "results_statistical_tests.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(t / "results_main_ci.csv", index=False)
    # across seeds (within) - Wilcoxon of PACEX_full vs each baseline
    allr = _combined(cfg)
    if not allr.empty:
        w = allr[allr.protocol == "within"].pivot_table(index="seed", columns="model", values="f1")
        if ref in w:
            pd.DataFrame([{"comparison": f"{ref} vs {m}", **wilcoxon_over_runs(w[ref].dropna(), w[m].dropna())}
                          for m in w.columns if m != ref]).to_csv(t / "results_wilcoxon_seeds.csv", index=False)
    # feature importance (text expert of seed-42 within model) - from a refit logistic on train only
    try:
        df = _data(cfg)
        from src.preprocessing.splits import within_corpus
        from src.features.multiview import TextView
        from sklearn.linear_model import LogisticRegression
        f = within_corpus(df, cfg, 42)
        from src.evaluation.experiments import _cap
        tr = df.iloc[_cap(f["train_idx"], df, cfg.get("runtime", {}).get("max_train_rows"), 42)]
        tv = TextView(cfg); tv.word.fit(tr.subject + " \n " + tr.body_text)
        lr = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced").fit(tv.word.transform(tr.subject + " \n " + tr.body_text), tr.label)
        names = tv.word.get_feature_names_out(); c = lr.coef_[0]
        idx = np.argsort(-np.abs(c))[:40]
        pd.DataFrame({"feature": names[idx], "weight": c[idx]}).to_csv(t / "results_feature_importance.csv", index=False)
    except Exception as exc:  # noqa: BLE001
        log.warning("feature importance failed: %s", exc)


def phase_N(cfg, log):
    from src.visualization.figures import make_all
    st = make_all(cfg)
    dump_json(st, P(cfg, "reports") / "figure_status.json")
    log.info("figures: %d done, %d pending", sum(v == "DONE" for v in st.values()), sum(v != "DONE" for v in st.values()))


def phase_O(cfg, log):
    from src.visualization.report import write_reports
    write_reports(cfg)


# ------------------------------------------------------------------------------------------------ main
def apply_smoke(cfg):
    """Small, fast settings for the SYNTHETIC pipeline test (never used for results)."""
    cfg["project"]["smoke"] = True
    cfg["paths"]["raw"] = "smoke_run/data/raw"
    cfg["project"]["seeds"] = [42, 123]
    cfg["runtime"].update({"loco_seeds": [42], "ablation_seeds": [42], "s2s_seeds": [42],
                           "ablation_protocols": ["within", "loco"]})
    cfg["pacex"]["cad"]["epochs"] = 8
    cfg["features"].update({"svd_dim": 32, "min_df": 1})
    cfg["evaluation"]["bootstrap"] = 100
    cfg["pacex"]["daca"]["min_labeled"] = 40
    cfg["pacex"]["daca"]["bootstrap"] = 200
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--phases", nargs="*", default=PHASES)
    ap.add_argument("--smoke", action="store_true", help="run on the SYNTHETIC fixture (writes to smoke_run/)")
    ap.add_argument("--continue-on-error", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.smoke:
        apply_smoke(cfg)
    log = get_logger("run_all", cfg); st = status_tracker(cfg)
    dump_json(environment_report(), P(cfg, "reports") / "environment.json")
    dump_json(cfg, P(cfg, "experiments") / "resolved_config.json")
    for ph in [p.upper() for p in a.phases]:
        fn = globals()[f"phase_{ph}"]
        log.info("=== PHASE %s: %s", ph, (fn.__doc__ or "").strip().split("\n")[0])
        try:
            fn(cfg, log)
            st.update("phases", ph, "DONE")
        except Exception as exc:  # noqa: BLE001
            st.update("phases", ph, "FAILED", traceback.format_exc()[-3000:])
            log.error("PHASE %s FAILED: %s", ph, exc)
            if not a.continue_on_error:
                log.error("stopping (use --continue-on-error to proceed)")
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
