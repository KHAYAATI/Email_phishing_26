"""Gate study for PACE-X v2.1 (extension, exploratory).

One set of out-of-fold expert scores, several gates. The six experts, corpus-balanced reweighting (CBR) and the
training rows are identical for every variant, so a difference between two variants is due to the gate alone.

  regimes   rand  three folds drawn message by message (as in PACE-X v2.1)
            camp  three folds that keep every campaign family on one side (GroupKFold on the campaign identifier)
            loco  up to four folds grouped by corpus (as in PACE-X v2.1)
  novelty   static: no novelty term; main: novelty as an additive term; full: novelty and its six interactions

PACEX2 is refitted here with the settings of the confirmatory run; its predictions are a check against `r1`.
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.models.pacex2 import PACEX2, V2Config, _Experts, _novelty, _novelty_stats, cbr_weights

GATES = {   # name: (regimes, novelty)
    "PACEX2": (("rand", "loco"), "full"),          # reference, as pre-registered
    "G_both_static": (("rand", "loco"), "static"),  # static stacking: same experts, same CBR, same two regimes
    "G_both_main": (("rand", "loco"), "main"),
    "G_rand_full": (("rand",), "full"),
    "G_rand_static": (("rand",), "static"),
    "G_loco_full": (("loco",), "full"),
    "G_loco_static": (("loco",), "static"),
    "G_camp_full": (("camp", "loco"), "full"),      # in-distribution regime with campaign-grouped folds
    "G_camp_static": (("camp", "loco"), "static"),
}


def campaign_groups(df: pd.DataFrame) -> np.ndarray:
    """Cluster of each message: thread / seed group for the modern sources, campaign family for the others."""
    camp = "c:" + df["campaign_id"].astype(str)
    if "group" in df:
        g = df["group"]
        camp = camp.where(g.isna(), "g:" + df["source"].astype(str) + ":" + g.astype(str))
    return camp.values


class _Gate:
    def __init__(self, novelty: str):
        self.novelty = novelty

    def _X(self, S, nov):
        Z = self.scaler.transform(S)
        if self.novelty == "static":
            return Z
        nz = ((nov - self.mu) / self.sd)[:, None]
        return np.hstack([Z, nz]) if self.novelty == "main" else np.hstack([Z, nz, Z * nz])

    def fit(self, S, nov, y, corpus, cfg):
        self.scaler = StandardScaler().fit(S)
        self.mu, self.sd = float(nov.mean()), float(nov.std() + 1e-6)
        w = cbr_weights(y, corpus, cfg.cbr_power) if cfg.cbr else None
        self.lr = LogisticRegression(C=1.0, max_iter=3000).fit(self._X(S, nov), y, sample_weight=w)
        return self

    def proba(self, S, nov):
        return self.lr.predict_proba(self._X(S, nov))[:, 1]


class GateStudy:
    def __init__(self, seed: int, cfg: V2Config | None = None, gates: dict | None = None):
        self.cfg, self.seed, self.gates = cfg or V2Config(), seed, gates or GATES

    def fit(self, df_tr, views_tr, df_val, views_val, n_word):
        c = self.cfg
        y = df_tr["label"].values.astype(int); corpus = df_tr["source"].values
        Xs, D, E = views_tr["text_sparse"].tocsr(), PACEX2.dense_view(df_tr, views_tr), views_tr.get("emb")
        self.kind = "knn" if E is not None else "maha"
        self.space = (lambda v: v["emb"]) if E is not None else (lambda v: v["text"][0])
        Dt = self.space(views_tr)
        n_exp = len([e for e in c.experts if e != "emb" or E is not None])
        need = {r for reg, _ in self.gates.values() for r in reg}
        self.oof = {}
        for reg in ("rand", "camp", "loco"):
            if reg not in need:
                continue
            if reg == "loco":
                groups = corpus; k = min(4, len(np.unique(groups)))
            elif reg == "rand":
                groups = np.random.RandomState(self.seed).randint(0, 3, len(y)); k = 3
            else:
                groups = campaign_groups(df_tr); k = min(3, len(np.unique(groups)))
            S = np.full((len(y), n_exp), np.nan); nov = np.zeros(len(y))
            for tr, te in GroupKFold(n_splits=k).split(Xs, y, groups):
                if len(np.unique(y[tr])) < 2:
                    continue
                ex = _Experts(c, n_word, self.seed).fit(Xs[tr], D[tr], y[tr], corpus[tr], None if E is None else E[tr])
                S[te] = ex.scores(Xs[te], D[te], None if E is None else E[te])
                nov[te] = _novelty(Dt[te], _novelty_stats(Dt[tr], self.kind), c.knn_k)
                del ex; gc.collect()
            ok = ~np.isnan(S).any(1)
            self.oof[reg] = (S[ok], nov[ok], y[ok], corpus[ok])
        self.g = {}
        for name, (regs, novelty) in self.gates.items():
            S, nov, yy, cc = (np.concatenate([self.oof[r][i] for r in regs]) for i in range(4))
            self.g[name] = _Gate(novelty).fit(S, nov, yy, cc, c)
        self.nstats = _novelty_stats(Dt, self.kind)
        self.experts = _Experts(c, n_word, self.seed).fit(Xs, D, y, corpus, E)
        self.active = self.experts.active
        Sv, nv = self._scores(df_val, views_val); yv = df_val["label"].values.astype(int)
        self.tau = {}
        for name, g in self.g.items():                     # abstention threshold on validation, as in PACE-X v2.1
            pv = g.proba(Sv, nv); conf = np.abs(pv - 0.5); err = (pv >= 0.5).astype(int) != yv
            o = np.argsort(-conf); risk = np.cumsum(err[o]) / np.arange(1, len(o) + 1)
            ok = np.where(risk <= c.target_risk)[0]
            self.tau[name] = float(conf[o][ok.max()]) if len(ok) else 0.5
        return self

    def _scores(self, df, views):
        S = self.experts.scores(views["text_sparse"].tocsr(), PACEX2.dense_view(df, views), views.get("emb"))
        return S, _novelty(self.space(views), self.nstats, self.cfg.knn_k)

    def predict_all(self, df, views) -> dict:
        S, nov = self._scores(df, views)
        out = {}
        for name, g in self.g.items():
            p = g.proba(S, nov)
            out[name] = {"p": p, "abstain": (np.abs(p - 0.5) < self.tau[name]).astype(int)}
        out["PACEX2"].update({"novelty": nov, **{f"s_{e}": S[:, j] for j, e in enumerate(self.active)}})
        return out

    def coefficients(self) -> dict:
        res = {}
        for name, g in self.g.items():
            w = g.lr.coef_.ravel().tolist(); k = len(self.active)
            d = dict(zip(self.active, w[:k]))
            if g.novelty != "static":
                d["novelty"] = w[k]
            if g.novelty == "full":
                d.update({f"{e}*novelty": v for e, v in zip(self.active, w[k + 1:])})
            res[name] = d
        return res
