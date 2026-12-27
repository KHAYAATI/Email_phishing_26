"""PACE-X: Provenance-Aware Counterfactual Evidence and Adaptive phishing detection - full model assembly.

    df ─► MultiView (text | structure | URL | metadata) ──► per-view experts (logistic, train-fitted)
      └► PGI graph evidence (inductive, out-of-fold) ─────► graph expert
      └► CAD evidence space Z_e (class-conditional source adversary + MP consistency) ─► CAD expert
    experts' logits + reliability (availability, entropy, disagreement, OOD) ─► RGEF gate ─► fused logit
    fused logit ─► UASD (temperature, uncertainty, abstention)  ─► {phishing | legitimate | abstain}
    DACA operates on the fused logit when a target window is available (see src/adaptation/daca.py).

Validation data are split by campaign groups into val_A (early stopping of CAD, gate fitting) and val_B
(temperature, abstention threshold). Test data are never touched during fit().
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

from src.counterfactual.cad import CAD
from src.counterfactual.transforms import random_mp
from src.features.multiview import MultiView
from src.fusion.rgef import RGEF, OODScorer
from src.graphs.pgi import PGI
from src.uncertainty.uasd import UASD

MODALITY_EXPERTS = {"text": ["text", "struct"], "url": ["url"], "meta": ["meta"], "graph": ["graph"]}


@dataclass
class Components:
    modalities: tuple = ("text", "url", "meta", "graph")
    cad: bool = True
    cec: bool = True
    adversary: str = "conditional"   # conditional | marginal | none
    gate: str = "reliability"        # early | late | fixed | availability | reliability
    uasd: bool = True
    extra: dict = field(default_factory=dict)

    def tag(self) -> str:
        return (f"mod={'+'.join(self.modalities)}|cad={int(self.cad)}|cec={int(self.cec)}|adv={self.adversary}"
                f"|gate={self.gate}|uasd={int(self.uasd)}")


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class PACEX:
    def __init__(self, cfg: dict, comp: Components, seed: int):
        self.cfg, self.comp, self.seed = cfg, comp, seed

    # --------------------------------------------------------------------------------------------- helpers
    def _dense(self, V, G=None):
        blocks = []
        if "text" in self.comp.modalities:
            blocks += [V["text"][0], V["struct"][0]]
        if "url" in self.comp.modalities:
            blocks += [V["url"][0], V["url"][1][:, None]]
        if "meta" in self.comp.modalities:
            blocks += [V["meta"][0], V["meta"][1][:, None]]
        return np.hstack(blocks) if blocks else None

    def _experts_active(self):
        ex = [e for m in self.comp.modalities for e in MODALITY_EXPERTS[m]]
        if self.comp.cad and self._dense_dim > 0:
            ex.append("cad")
        return ex

    # --------------------------------------------------------------------------------------------- fit
    def fit(self, df_tr: pd.DataFrame, df_val: pd.DataFrame, source_ids_tr: np.ndarray, mv: MultiView | None = None):
        cfg, c, seed = self.cfg, self.comp, self.seed
        y_tr = df_tr["label"].values.astype(int)
        self.mv = mv if mv is not None else MultiView(cfg).fit(df_tr)   # mv must be fitted on df_tr only
        V_tr = self.mv.transform(df_tr)
        # val_A / val_B (group split, deterministic)
        g = df_val["campaign_id"].values if "campaign_id" in df_val else np.arange(len(df_val))
        a, b = next(GroupShuffleSplit(1, test_size=0.5, random_state=seed).split(df_val, groups=g))
        self.vA, self.vB = df_val.iloc[a], df_val.iloc[b]

        self.experts, self.ood = {}, {}
        feats_tr = {"text": V_tr["text_sparse"], "struct": V_tr["struct"][0], "url": V_tr["url"][0], "meta": V_tr["meta"][0]}
        avail_tr = {"text": np.ones(len(df_tr)), "struct": np.ones(len(df_tr)), "url": V_tr["url"][1], "meta": V_tr["meta"][1]}
        dense_view = {"text": V_tr["text"][0], "struct": V_tr["struct"][0], "url": V_tr["url"][0], "meta": V_tr["meta"][0]}
        for e in ("text", "struct", "url", "meta"):
            if e not in [x for m in c.modalities for x in MODALITY_EXPERTS[m]]:
                continue
            m = avail_tr[e] > 0
            if m.sum() < 20 or len(np.unique(y_tr[m])) < 2:
                continue  # modality absent from training data: expert disabled (reported)
            C = 4.0 if e == "text" else 1.0
            self.experts[e] = LogisticRegression(C=C, max_iter=3000, class_weight="balanced",
                                                 random_state=seed).fit(feats_tr[e][m], y_tr[m])
            self.ood[e] = OODScorer().fit(dense_view[e], avail_tr[e])
        if "graph" in c.modalities:
            self.pgi = PGI(seed=seed).fit(df_tr, V_tr["text"][0], y_tr)
            Gtr = self.pgi.G_train_oof
            self.experts["graph"] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Gtr, y_tr)
            self.ood["graph"] = OODScorer().fit(Gtr)
        X_tr = self._dense(V_tr)
        self._dense_dim = 0 if X_tr is None else X_tr.shape[1]
        if c.cad and self._dense_dim > 0:
            p = cfg["pacex"]["cad"]
            X_cf = self._dense(self.mv.transform(random_mp(df_tr, seed))) if c.cec else None
            VA = self.mv.transform(self.vA)
            self.cad = CAD(hidden=p["hidden"], epochs=p["epochs"], lr=p["lr"], batch=p["batch"],
                           lambda_adv=p["lambda_adv"] if c.adversary != "none" else 0.0, adversary=c.adversary,
                           lambda_cec=p["lambda_cec"] if c.cec else 0.0, weight_decay=p["weight_decay"], seed=seed)
            self.cad.fit(X_tr, y_tr, source_ids_tr, X_cf=X_cf, X_val=self._dense(VA), y_val=self.vA["label"].values)
            self.ood["cad"] = OODScorer().fit(X_tr)
        self.names = [e for e in ("text", "struct", "url", "meta", "graph", "cad") if e in self.experts or
                      (e == "cad" and hasattr(self, "cad"))]
        # gate on val_A ------------------------------------------------------------------------------
        if self.vA["label"].nunique() < 2 or self.vB["label"].nunique() < 2:
            # tiny / single-class validation half: use the whole validation set for both roles (logged)
            self.val_note = "val_A/val_B single-class -> full validation set used for gate and calibration"
            self.vA = self.vB = df_val
            if df_val["label"].nunique() < 2:
                raise ValueError("validation set contains a single class; enlarge splits.val_size")
        LA, AA, OA = self._expert_matrix(self.vA)
        yA = self.vA["label"].values
        if c.gate == "early":
            # early fusion = one model on the concatenated TRAIN features (graph evidence out-of-fold)
            blocks = [X_tr] if X_tr is not None else []
            if "graph" in c.modalities:
                blocks.append(self.pgi.G_train_oof)
            self.early = LogisticRegression(max_iter=3000, class_weight="balanced").fit(np.hstack(blocks), y_tr)
        else:
            self.gate = RGEF(c.gate, l2=cfg["pacex"]["rgef"]["l2"]).fit(LA, AA, OA, yA)
        # UASD on val_B --------------------------------------------------------------------------------
        if c.uasd:
            zB, dB, oB = self._fused(self.vB)
            self.uasd = UASD(cfg["pacex"]["uasd"]["target_risk"]).fit(zB, self.vB["label"].values, dB, oB)
        return self

    def _early_X(self, df):
        V = self.mv.transform(df)
        X = self._dense(V)
        blocks = [X] if X is not None else []
        if "graph" in self.comp.modalities:
            blocks.append(self.pgi.transform(df, V["text"][0]))
        return np.hstack(blocks)

    def _expert_matrix(self, df):
        V = self.mv.transform(df)
        n = len(df)
        L, A, O = [], [], []
        src = {"text": (V["text_sparse"], np.ones(n), V["text"][0]), "struct": (V["struct"][0], np.ones(n), V["struct"][0]),
               "url": (V["url"][0], V["url"][1], V["url"][0]), "meta": (V["meta"][0], V["meta"][1], V["meta"][0])}
        for e in self.names:
            if e in src:
                X, a, D = src[e]
                l = self.experts[e].decision_function(X)
                o = self.ood[e].score(D)
            elif e == "graph":
                G = self.pgi.transform(df, V["text"][0])
                l, a, o = self.experts["graph"].decision_function(G), np.ones(n), self.ood["graph"].score(G)
            else:  # cad
                Xd = self._dense(V)
                l, a, o = self.cad.predict_logit(Xd), np.ones(n), self.ood["cad"].score(Xd)
            L.append(l * (a > 0)); A.append(a); O.append(o * (a > 0))
        return np.column_stack(L), np.column_stack(A), np.column_stack(O)

    def _fused(self, df):
        L, A, O = self._expert_matrix(df)
        if self.comp.gate == "early":
            z = _logit(self.early.predict_proba(self._early_X(df))[:, 1])
            g = A / np.maximum(A.sum(1, keepdims=True), 1)
        else:
            z = self.gate.fused_logit(L, A, O)
            g = self.gate.weights(L, A, O)
        F = (g * L).sum(1)
        disagreement = (g * np.abs(L - F[:, None])).sum(1)
        ood = (g * O).sum(1)
        return z, disagreement, ood

    # --------------------------------------------------------------------------------------------- predict
    def predict(self, df: pd.DataFrame) -> dict:
        z, d, o = self._fused(df)
        L, A, O = self._expert_matrix(df)
        out = {"logit": z, "experts": dict(zip(self.names, L.T)), "availability": dict(zip(self.names, A.T))}
        if self.comp.gate != "early":
            out["gate_weights"] = dict(zip(self.names, self.gate.weights(L, A, O).T))
        if self.comp.uasd:
            out.update(self.uasd.decide(z, d, o))
        else:
            out.update({"p_phishing": 1 / (1 + np.exp(-np.clip(z, -30, 30))), "action": None, "uncertainty": d})
        return out

    def n_params(self) -> int:
        n = 0
        for m in self.experts.values():
            n += m.coef_.size + 1
        if hasattr(self, "cad"):
            n += self.cad.n_params()
        if hasattr(self, "gate"):
            n += self.gate.th.size
        return int(n)
