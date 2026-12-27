"""Experiment runners for phases F-L. Every run saves its configuration tag, predictions and metrics; existing
prediction files are re-used (resume). Failures are recorded in the integrity status, never swallowed."""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from src.adaptation.daca import controlled_adaptation, drift_report, threshold_only
from src.counterfactual.transforms import FAMILIES
from src.evaluation.metrics import all_metrics
from src.models.baselines import Baseline
from src.models.pacex import PACEX, Components
from src.preprocessing.splits import check_fold
from src.uncertainty.uasd import risk_coverage
from src.utils import P, Timer, dump_json, get_logger, peak_memory_mb, set_seed, status_tracker


def _cap(idx: np.ndarray, df: pd.DataFrame, cap, seed: int) -> np.ndarray:
    """Optional, logged training-size cap (group-preserving) for CPU budgets."""
    if not cap or len(idx) <= cap:
        return idx
    camp = df["campaign_id"].values[idx]
    rng = np.random.RandomState(seed)
    groups = rng.permutation(np.unique(camp))
    keep, n = [], 0
    for g in groups:
        sel = idx[camp == g]
        keep.append(sel); n += len(sel)
        if n >= cap:
            break
    return np.concatenate(keep)


def _pred_path(cfg, protocol, fold_name, model_tag, seed) -> Path:
    safe = lambda s: "".join(ch if ch.isalnum() or ch in "-_.=+" else "_" for ch in s)  # noqa: E731
    d = P(cfg, "predictions") / safe(protocol)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{safe(fold_name)}__{safe(model_tag)}__s{seed}.pkl"


def _curve(cfg, protocol, fold, model, seed, data):
    d = P(cfg, "experiments") / "training_curves"
    d.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_.=+" else "_" for ch in f"{protocol}__{fold}__{model}__s{seed}")
    dump_json({"protocol": protocol, "fold": fold, "model": model, "seed": seed, **data}, d / f"{safe}.json")


def _save(path, df_te, p, extra=None):
    out = pd.DataFrame({"uid": df_te["uid"].values, "source": df_te["source"].values, "y": df_te["label"].values, "p": p})
    for k, v in (extra or {}).items():
        out[k] = v
    out.to_pickle(path)
    return out


def run_baselines(cfg, df, protocol, folds, models=None) -> pd.DataFrame:
    log = get_logger("baselines", cfg); st = status_tracker(cfg)
    models = models or cfg["models"]["baselines"]
    rows = []
    for fold in folds:
        seed = fold["meta"]["seed"]; set_seed(seed)
        tr = _cap(fold["train_idx"], df, cfg.get("runtime", {}).get("max_train_rows"), seed)
        d_tr, d_te = df.iloc[tr], df.iloc[fold["test_idx"]]
        chk = check_fold(df, fold)
        mv = None
        for name in models:
            path = _pred_path(cfg, protocol, fold["name"], name, seed)
            key = f"{protocol}|{fold['name']}|{name}|s{seed}"
            try:
                if path.exists():
                    pr = pd.read_pickle(path); t_fit = t_inf = np.nan; npar = None
                else:
                    if mv is None:
                        from src.features.multiview import MultiView
                        mv = MultiView(cfg).fit(d_tr); V_tr = mv.transform(d_tr); V_te = mv.transform(d_te)
                    m = Baseline(name, seed, cfg["project"]["n_jobs"])
                    with Timer() as t1:
                        m.fit(d_tr, V_tr, d_tr["label"].values)
                    with Timer() as t2:
                        p = m.predict_proba(d_te, V_te)
                    pr = _save(path, d_te, p); t_fit, t_inf, npar = t1.seconds, t2.seconds, m.n_params()
                    if name == "mlp" and hasattr(m.m, "loss_curve_"):
                        _curve(cfg, protocol, fold["name"], "mlp", seed, {"train_loss": list(map(float, m.m.loss_curve_)),
                               "val_accuracy": list(map(float, getattr(m.m, "validation_scores_", None) or []))})
                    if m.backend != name and not getattr(run_baselines, "_warned", False):
                        log.info("%s backend: %s", name, m.backend); run_baselines._warned = True
                met = all_metrics(pr["y"].values, pr["p"].values)
                rows.append({"protocol": protocol, "fold": fold["name"], "model": name, "seed": seed,
                             "train_n": len(tr), "fit_s": t_fit, "infer_ms_per_email": 1000 * t_inf / max(1, len(d_te)),
                             "n_params": npar, "peak_mem_mb": peak_memory_mb(),
                             "groups_crossing": str(chk["groups_crossing_train_test"]), **met})
                st.update("experiments", key, "DONE")
            except Exception as exc:
                log.error("%s failed: %s", key, exc)
                st.update("experiments", key, "FAILED", traceback.format_exc()[-1500:])
    return pd.DataFrame(rows)


def run_pacex(cfg, df, protocol, folds, comps: dict[str, Components], keep_models=False):
    log = get_logger("pacex", cfg); st = status_tracker(cfg)
    rows, models = [], {}
    src_codes = {s: i for i, s in enumerate(sorted(df["source"].unique()))}
    for fold in folds:
        seed = fold["meta"]["seed"]; set_seed(seed)
        tr = _cap(fold["train_idx"], df, cfg.get("runtime", {}).get("max_train_rows"), seed)
        d_tr, d_va, d_te = df.iloc[tr], df.iloc[fold["val_idx"]], df.iloc[fold["test_idx"]]
        s_tr = d_tr["source"].map(src_codes).values
        s_tr = pd.Series(s_tr).astype("category").cat.codes.values  # compact ids for the adversary
        mv = None                                                   # one train-fitted MultiView shared by all configs of this fold
        for tag, comp in comps.items():
            path = _pred_path(cfg, protocol, fold["name"], "PACEX_" + tag, seed)
            key = f"{protocol}|{fold['name']}|PACEX_{tag}|s{seed}"
            try:
                if path.exists() and not keep_models:
                    pr = pd.read_pickle(path); t_fit = t_inf = np.nan; npar = None
                    tj = path.with_suffix(".timing.json")          # timings survive a resumed run
                    if tj.exists():
                        _t = json.loads(tj.read_text()); t_fit, t_inf, npar = _t["fit_s"], _t["infer_s"], _t.get("n_params")
                else:
                    if mv is None:
                        from src.features.multiview import MultiView
                        mv = MultiView(cfg).fit(d_tr)
                    with Timer() as t1:
                        m = PACEX(cfg, comp, seed).fit(d_tr, d_va, s_tr, mv=mv)
                    with Timer() as t2:
                        out = m.predict(d_te)
                    extra = {"uncertainty": out.get("uncertainty"), "action": out.get("action"), "logit": out["logit"]}
                    extra.update({f"e_{k}": v for k, v in out["experts"].items()})
                    extra.update({f"g_{k}": v for k, v in out.get("gate_weights", {}).items()})
                    pr = _save(path, d_te, out["p_phishing"], {k: v for k, v in extra.items() if v is not None})
                    t_fit, t_inf, npar = t1.seconds, t2.seconds, m.n_params()
                    path.with_suffix(".timing.json").write_text(json.dumps({"fit_s": t_fit, "infer_s": t_inf, "n_params": npar}))
                    if hasattr(m, "cad"):
                        _curve(cfg, protocol, fold["name"], "PACEX_" + tag + "_CAD", seed,
                               {"val_logloss": [h["val_logloss"] for h in m.cad.history],
                                "train_logloss": [h.get("train_logloss") for h in m.cad.history]})
                    if keep_models:
                        models[(fold["name"], tag, seed)] = (m, fold)
                met = all_metrics(pr["y"].values, pr["p"].values)
                row = {"protocol": protocol, "fold": fold["name"], "model": "PACEX_" + tag, "config": comp.tag(),
                       "seed": seed, "train_n": len(tr), "fit_s": t_fit,
                       "infer_ms_per_email": 1000 * t_inf / max(1, len(d_te)), "n_params": npar,
                       "peak_mem_mb": peak_memory_mb(), **met}
                if "action" in pr and pr["action"].notna().any():
                    acc = pr["action"] != "abstain"
                    row["coverage"] = float(acc.mean())
                    if acc.any():
                        sel = all_metrics(pr["y"][acc].values, pr["p"][acc].values) if pr["y"][acc].nunique() == 2 else {}
                        row["selective_risk"] = float(((pr["p"][acc] >= 0.5).astype(int) != pr["y"][acc]).mean())
                        row["selective_fpr"] = sel.get("fpr", np.nan)
                        row["selective_recall"] = sel.get("recall", np.nan)
                    rc = risk_coverage(pr["y"].values, pr["p"].values, pr["uncertainty"].values)
                    row["AURC"] = rc["AURC"]
                rows.append(row)
                st.update("experiments", key, "DONE")
            except Exception as exc:
                log.error("%s failed: %s", key, exc)
                st.update("experiments", key, "FAILED", traceback.format_exc()[-1500:])
        # free the fold's cached views (they would otherwise survive through the last model -> OOM on large data)
        if mv is not None:
            mv._cache.clear()
        for k_, (mm, _) in models.items():
            if hasattr(mm, "mv"):
                mm.mv._cache.clear()
        mv = None; m = None  # noqa: F841
        import gc; gc.collect()
    return pd.DataFrame(rows), models


def consistency_eval(cfg, model: PACEX, df_te: pd.DataFrame, seed: int, max_n: int = 3000) -> pd.DataFrame:
    """CEC evaluation (RQ3) and controlled adversarial evaluation (RQ-H): MP / EV / SEM families."""
    import random

    rng = random.Random(seed)
    d = df_te.sample(min(len(df_te), max_n), random_state=seed)
    base = model.predict(d)["p_phishing"]
    rows = []
    for fam, fns in FAMILIES.items():
        for name, fn in fns.items():
            if fam == "SEM":
                sub = d[d["label"] == (0 if "legit" in name else 1)]
                if sub.empty:
                    continue
                p0 = base[d.index.get_indexer(sub.index)]
                p1 = model.predict(fn(sub, rng))["p_phishing"]
                expected = +1 if "legit" in name else -1
                rows.append({"family": fam, "transform": name, "n": len(sub),
                             "mean_delta_p": float(np.mean(p1 - p0)),
                             "directional_agreement": float(np.mean(np.sign(p1 - p0) == expected)),
                             "flip_rate": float(np.mean((p0 >= 0.5) != (p1 >= 0.5)))})
            else:
                p1 = model.predict(fn(d, rng))["p_phishing"]
                y = d["label"].values
                rows.append({"family": fam, "transform": name, "n": len(d),
                             "flip_rate": float(np.mean((base >= 0.5) != (p1 >= 0.5))),
                             "mean_abs_delta_p": float(np.mean(np.abs(p1 - base))),
                             "recall_clean": float(np.mean(base[y == 1] >= 0.5)) if (y == 1).any() else np.nan,
                             "recall_transformed": float(np.mean(p1[y == 1] >= 0.5)) if (y == 1).any() else np.nan,
                             "robustness_retention": (float(np.mean(p1[y == 1] >= 0.5)) /
                                                      max(1e-9, float(np.mean(base[y == 1] >= 0.5)))) if (y == 1).any() else np.nan})
    return pd.DataFrame(rows)


def prevalence_eval(y, p, grid, seed=0, n=2000) -> pd.DataFrame:
    """Resample the (fixed-threshold) test predictions at several phishing prevalences (RQ-I)."""
    rng = np.random.RandomState(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rows = []
    for pi in grid:
        k = max(1, int(round(pi * n)))
        if len(pos) == 0 or len(neg) == 0:
            break
        idx = np.concatenate([rng.choice(pos, k, replace=True), rng.choice(neg, n - k, replace=True)])
        m = all_metrics(y[idx], p[idx])
        rows.append({"prevalence": pi, **{k_: m[k_] for k_ in ("precision", "recall", "f1", "fpr", "mcc", "pr_auc")}})
    return pd.DataFrame(rows)


def daca_eval(cfg, model: PACEX, fold: dict, df: pd.DataFrame, seed: int, budgets=(50, 200, 500)) -> pd.DataFrame:
    """RQ7 - controlled adaptation on a held-out corpus (LOCO target). Log: logs/daca_attempts.jsonl"""
    rng = np.random.RandomState(seed)
    d_te = df.iloc[fold["test_idx"]]
    out = model.predict(d_te); z = out["logit"]; y = d_te["label"].values
    zB = model.predict(model.vB)["logit"]; yB = model.vB["label"].values
    rep = drift_report(zB, z, y_val=yB)
    rows = []
    perm = rng.permutation(len(y))
    for k in budgets:
        if k >= len(y) // 2:
            continue
        ad, ev = perm[:k], perm[k:]
        base = all_metrics(y[ev], 1 / (1 + np.exp(-z[ev])))
        rows.append({"budget": k, "strategy": "none", **base, **rep})
        t = threshold_only(z[ad], y[ad])
        rows.append({"budget": k, "strategy": "threshold_only", **all_metrics(y[ev], 1 / (1 + np.exp(-z[ev])), t)})
        rec = controlled_adaptation(z[ad], y[ad], zB, yB, cfg["pacex"]["daca"], seed,
                                    P(cfg, "logs") / "daca_attempts.jsonl", tag=f"{fold['name']}|k={k}|s{seed}")
        if rec["decision"] == "ACCEPT":
            a, b = rec["params"]
            rows.append({"budget": k, "strategy": "controlled_accepted", **all_metrics(y[ev], 1 / (1 + np.exp(-(a * z[ev] + b))))})
        else:
            rows.append({"budget": k, "strategy": "controlled_rejected->none", "reject_reasons": "; ".join(rec["reasons"]), **base})
    return pd.DataFrame(rows)


def write_table(df: pd.DataFrame, cfg, name: str):
    path = P(cfg, "tables") / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def save_fold_index(cfg, protocol, folds):
    dump_json([{"name": f["name"], "meta": f["meta"], "n_train": len(f["train_idx"]), "n_val": len(f["val_idx"]),
                "n_test": len(f["test_idx"])} for f in folds], P(cfg, "experiments") / f"folds_{protocol}.json")
