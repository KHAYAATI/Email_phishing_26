"""PACE-X v2 - Provenance-Aware Cross-corpus Evidence committee.

Design motivated by the v1 findings (corpus shift dominates; high-capacity models over-fit corpus artefacts; linear
and naive-Bayes text models transfer best on different corpora; fused probabilities rank errors better than the
combined uncertainty score). All choices below are fixed a priori; nothing is tuned on test data.

  CAP  Corpus-Artefact Pruning: n-gram features whose presence predicts the corpus of origin *within a class*
       (chi-square against the corpus label, computed separately for each class, max over classes) are removed;
       a priori the top 10 % of features by that score.  Fitted on training rows only.
  CBR  Corpus-Balanced Reweighting: sample weight proportional to n(corpus, class)^-1/2, so that no corpus/class cell
       dominates the decision boundary.
  SCV  Security-Cue View: era-independent cues (credential, urgency, payment, reward and action lures; URL shape;
       formatting) that do not depend on the vocabulary of one corpus.
  EXP  Diverse expert committee: NB-SVM (word presence), logistic regression (character n-grams), multinomial NB
       (words), linear SVM (words + characters), gradient boosting (security cues + structure + URL + metadata).
  NCS  Novelty-Conditioned Stacking gate: the fusion is learned on two kinds of out-of-fold expert scores - scores on
       random held-out folds (in-distribution regime) and scores on held-out *corpora* (shift regime) - together
       with a novelty score (diagonal Mahalanobis distance of the message to the training data in the text SVD
       space) and its interactions with every expert score.  The gate therefore learns which experts to trust as a
       function of how far a message lies from the training distribution, instead of one weighting for all messages.
       Variant "loco" (LSG) uses only the cross-corpus scores; "random" only the in-distribution scores.
  CCA  Confidence abstention: a message is decided automatically only if |p - 0.5| exceeds a threshold chosen on
       validation data for a 1 % target risk.
"""
from __future__ import annotations

import gc
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.features.multiview import text_of

# ------------------------------------------------------------------------------------------------- security cues
_LEX = {
    "credential": r"password|passcode|log ?in|sign ?in|verify|verification|credential|username|account|ssn|pin\b|otp|2fa",
    "urgency": r"urgent|immediately|within \d+ ?(hours|days)|24 ?hours|48 ?hours|expire|suspend|locked|disabled|deactivat|"
               r"final notice|last chance|action required|asap|unusual activity|unauthori[sz]ed",
    "payment": r"invoice|payment|paypal|bank|wire|transfer|refund|billing|credit card|card number|bitcoin|crypto|wallet|"
               r"tax|irs|overdue|balance",
    "reward": r"winner|won|prize|congratulation|free|gift|reward|bonus|lottery|claim|selected|inheritance|million",
    "action": r"click here|click below|click the link|follow the link|open the attachment|download|update your|"
              r"confirm your|reset your|validate your|review your|reactivate",
    "brand": r"microsoft|office ?365|outlook|google|apple|icloud|amazon|netflix|paypal|dhl|fedex|ups\b|usps|docusign|"
             r"wells fargo|chase|bank of america|facebook|instagram|whatsapp|linkedin",
    "generic_greeting": r"dear (customer|user|client|member|valued|account holder|sir|madam|friend)",
    "threat": r"legal action|police|arrest|lawsuit|penalt|fine\b|court",
}
_LEX_RE = {k: re.compile(r"(?i)\b(?:" + v + r")") for k, v in _LEX.items()}
_URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"'()]+")
_SHORT = re.compile(r"(?i)\b(bit\.ly|tinyurl|goo\.gl|t\.co|ow\.ly|is\.gd|buff\.ly|rebrand\.ly|cutt\.ly|shorturl)\b")
_IPURL = re.compile(r"(?i)https?://\d{1,3}(\.\d{1,3}){3}")


def security_cues(df: pd.DataFrame) -> np.ndarray:
    t = text_of(df)
    n_words = t.str.split().str.len().fillna(0).astype(float) + 1.0
    cols = []
    for k, rx in _LEX_RE.items():
        c = t.map(lambda s, r=rx: len(r.findall(s))).astype(float)
        cols += [np.log1p(c), c / n_words]
    urls = t.map(lambda s: _URL.findall(s))
    n_url = urls.map(len).astype(float)
    cols += [np.log1p(n_url),
             urls.map(lambda u: float(np.mean([len(x) for x in u])) if u else 0.0).map(np.log1p),
             urls.map(lambda u: float(max((x.count(".") for x in u), default=0))),
             urls.map(lambda u: float(any("@" in x for x in u))),
             t.map(lambda s: float(bool(_SHORT.search(s)))), t.map(lambda s: float(bool(_IPURL.search(s)))),
             urls.map(lambda u: float(np.mean([x.lower().startswith("https") for x in u])) if u else 0.0),
             np.log1p(t.str.len().astype(float)), np.log1p(n_words),
             t.str.count(r"[A-Z]").astype(float) / (t.str.len() + 1), t.str.count("!").astype(float) / n_words,
             t.str.count(r"\$|€|£|USD|EUR").astype(float) / n_words, t.str.count(r"\d").astype(float) / (t.str.len() + 1),
             t.str.contains(r"(?i)<html|<a\s|href=", regex=True).astype(float)]
    return np.nan_to_num(np.column_stack([np.asarray(c, dtype=float) for c in cols]))


# ------------------------------------------------------------------------------------------------- components
@dataclass
class V2Config:
    cap: bool = False               # v2.1: CAP moved to the ablation (no demonstrated benefit in the v2.0 run)
    cap_frac: float = 0.10
    cbr: bool = True
    cbr_power: float = 0.5
    experts: tuple = ("nbsvm", "lr_char", "mnb", "svm", "cue_gbm", "emb")   # "emb" used only when embeddings are given
    stacking: str = "ncs"           # "ncs" (novelty-conditioned, both regimes), "loco", "random", "mean" (no learning)
    inner_folds: int = 5
    target_risk: float = 0.01
    novelty: str = "auto"           # "auto": kNN cosine in embedding space when available, else SVD Mahalanobis
    knn_k: int = 10
    tag: str = "PACEX2_full"
    extra: dict = field(default_factory=dict)


def cap_mask(Xbin: sp.csr_matrix, y: np.ndarray, corpus: np.ndarray, frac: float) -> np.ndarray:
    """Keep-mask that removes the `frac` features with the highest within-class corpus association."""
    score = np.zeros(Xbin.shape[1])
    for c in (0, 1):
        m = y == c
        if m.sum() < 50 or len(np.unique(corpus[m])) < 2:
            continue
        s, _ = chi2(Xbin[m], corpus[m])
        score = np.maximum(score, np.nan_to_num(s) / m.sum())
    nz = np.asarray(Xbin.sum(0)).ravel() > 0
    keep = np.ones(Xbin.shape[1], bool)
    if frac > 0 and nz.sum():
        k = int(frac * nz.sum())
        if k:
            keep[np.argsort(-np.where(nz, score, -1))[:k]] = False
    return keep


def cbr_weights(y: np.ndarray, corpus: np.ndarray, power: float) -> np.ndarray:
    key = pd.Series(corpus.astype(str)) + "|" + pd.Series(y.astype(str))
    n = key.map(key.value_counts()).values.astype(float)
    w = n ** (-power)
    return w / w.mean()


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class _Experts:
    """Fits the expert committee on one training set and returns their real-valued scores."""

    def __init__(self, cfg: V2Config, n_word: int, seed: int):
        self.cfg, self.n_word, self.seed = cfg, n_word, seed

    def fit(self, Xs: sp.csr_matrix, D: np.ndarray, y: np.ndarray, corpus: np.ndarray, E: np.ndarray | None = None):
        c = self.cfg
        self.active = [e for e in c.experts if e != "emb" or E is not None]
        Xb = (Xs > 0).astype(np.float32).tocsr()
        self.keep = cap_mask(Xb, y, corpus, c.cap_frac) if c.cap else np.ones(Xs.shape[1], bool)
        w = cbr_weights(y, corpus, c.cbr_power) if c.cbr else np.ones(len(y))
        kw, kc = self.keep[: self.n_word], self.keep[self.n_word:]
        Xw, Xc, Xwb = Xs[:, : self.n_word][:, kw], Xs[:, self.n_word:][:, kc], Xb[:, : self.n_word][:, kw]
        Xall = Xs[:, self.keep]
        self.m = {}
        if "nbsvm" in c.experts:                      # Wang & Manning (2012) NB-weighted logistic regression
            p = np.asarray(Xwb[y == 1].sum(0)).ravel() + 1.0; q = np.asarray(Xwb[y == 0].sum(0)).ravel() + 1.0
            self.r = np.log((p / p.sum()) / (q / q.sum())).astype(np.float32)
            self.m["nbsvm"] = LogisticRegression(C=1.0, max_iter=2000, random_state=self.seed).fit(Xwb.multiply(self.r).tocsr(), y, sample_weight=w)
        if "lr_char" in c.experts:
            self.m["lr_char"] = LogisticRegression(C=4.0, max_iter=2000, random_state=self.seed).fit(Xc, y, sample_weight=w)
        if "mnb" in c.experts:
            self.m["mnb"] = MultinomialNB(alpha=0.1).fit(Xw, y, sample_weight=w)
        if "svm" in c.experts:
            self.m["svm"] = LinearSVC(C=0.5, random_state=self.seed).fit(Xall, y, sample_weight=w)
        if "cue_gbm" in c.experts:
            self.m["cue_gbm"] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=self.seed).fit(D, y, sample_weight=w)
        if "emb" in self.active:                      # frozen sentence-encoder embeddings (GPU-computed upstream)
            self.m["emb"] = LogisticRegression(C=4.0, max_iter=3000, random_state=self.seed).fit(E, y, sample_weight=w)
        return self

    def scores(self, Xs: sp.csr_matrix, D: np.ndarray, E: np.ndarray | None = None) -> np.ndarray:
        kw, kc = self.keep[: self.n_word], self.keep[self.n_word:]
        out = []
        for e in self.active:
            m = self.m[e]
            if e == "nbsvm":
                X = (Xs[:, : self.n_word][:, kw] > 0).astype(np.float32).multiply(self.r).tocsr()
                out.append(m.decision_function(X))
            elif e == "lr_char":
                out.append(m.decision_function(Xs[:, self.n_word:][:, kc]))
            elif e == "mnb":
                lp = m.predict_log_proba(Xs[:, : self.n_word][:, kw]); out.append(lp[:, 1] - lp[:, 0])
            elif e == "svm":
                out.append(m.decision_function(Xs[:, self.keep]))
            elif e == "cue_gbm":
                out.append(_logit(m.predict_proba(D)[:, 1]))
            elif e == "emb":
                out.append(m.decision_function(E))
        return np.clip(np.column_stack(out), -30, 30)


def _novelty_stats(Dt: np.ndarray, kind: str = "maha"):
    if kind == "knn":
        return ("knn", Dt.astype(np.float32))
    return ("maha", Dt.mean(0), Dt.std(0) + 1e-6)


def _novelty(Dt: np.ndarray, stats, k: int = 10) -> np.ndarray:
    if stats[0] == "knn":                             # 1 - mean cosine similarity to the k nearest training messages
        from src.features.embeddings import knn_novelty
        return knn_novelty(Dt, stats[1], k=k)
    _, mu, sd = stats
    return np.log1p(np.mean(((Dt - mu) / sd) ** 2, axis=1))


class PACEX2:
    def __init__(self, cfg: V2Config | None = None, seed: int = 42):
        self.cfg, self.seed = cfg or V2Config(), seed

    def _meta_X(self, S, nov):
        Z = self.scaler.transform(S)
        if self.cfg.stacking != "ncs":
            return Z
        nz = ((nov - self.nov_mu) / self.nov_sd)[:, None]
        return np.hstack([Z, nz, Z * nz])

    @staticmethod
    def dense_view(df: pd.DataFrame, views: dict) -> np.ndarray:
        return np.hstack([security_cues(df), views["struct"][0], views["url"][0], views["meta"][0],
                          np.column_stack([views["url"][1], views["meta"][1]])])

    def _nov_space(self, views):
        return views["emb"] if self.nkind == "knn" else views["text"][0]

    def fit(self, df_tr: pd.DataFrame, views_tr: dict, df_val: pd.DataFrame, views_val: dict, n_word: int):
        c = self.cfg
        y = df_tr["label"].values.astype(int); corpus = df_tr["source"].values
        Xs, D = views_tr["text_sparse"].tocsr(), self.dense_view(df_tr, views_tr)
        E = views_tr.get("emb")
        self.n_word = n_word
        self.nkind = "knn" if (c.novelty in ("auto", "knn") and E is not None) else "maha"
        # ---- gate: out-of-fold expert scores (cross-corpus and/or in-distribution regimes)
        Dt = self._nov_space(views_tr)
        if c.stacking in ("loco", "random", "ncs"):
            regimes = {"loco": ["loco"], "random": ["random"], "ncs": ["random", "loco"]}[c.stacking]
            S_all, nov_all, y_all, c_all = [], [], [], []
            for reg in regimes:
                if reg == "loco":
                    groups = corpus; k = min(c.inner_folds if c.stacking == "loco" else 4, len(np.unique(groups)))
                else:
                    groups = np.random.RandomState(self.seed).randint(0, 3, len(y)); k = 3
                n_exp = len([e for e in c.experts if e != "emb" or E is not None])
                oof = np.full((len(y), n_exp), np.nan); nov = np.zeros(len(y))
                for tr, te in GroupKFold(n_splits=k).split(Xs, y, groups):
                    if len(np.unique(y[tr])) < 2:
                        continue
                    ex = _Experts(c, n_word, self.seed).fit(Xs[tr], D[tr], y[tr], corpus[tr], None if E is None else E[tr])
                    oof[te] = ex.scores(Xs[te], D[te], None if E is None else E[te])
                    nov[te] = _novelty(Dt[te], _novelty_stats(Dt[tr], self.nkind), c.knn_k)
                    del ex; gc.collect()
                ok = ~np.isnan(oof).any(1)
                S_all.append(oof[ok]); nov_all.append(nov[ok]); y_all.append(y[ok]); c_all.append(corpus[ok])
            S_all, nov_all = np.vstack(S_all), np.concatenate(nov_all)
            y_all, c_all = np.concatenate(y_all), np.concatenate(c_all)
            self.scaler = StandardScaler().fit(S_all)
            self.nov_mu, self.nov_sd = float(nov_all.mean()), float(nov_all.std() + 1e-6)
            wmeta = cbr_weights(y_all, c_all, c.cbr_power) if c.cbr else None
            self.meta = LogisticRegression(C=1.0, max_iter=3000).fit(self._meta_X(S_all, nov_all), y_all, sample_weight=wmeta)
        self.nstats = _novelty_stats(Dt, self.nkind)
        self.experts = _Experts(c, n_word, self.seed).fit(Xs, D, y, corpus, E)
        self.active = self.experts.active
        if c.stacking == "mean":           # no learned gate: Platt-scale the mean standardised score on validation
            Sv = self.experts.scores(views_val["text_sparse"].tocsr(), self.dense_view(df_val, views_val), views_val.get("emb"))
            self.scaler = StandardScaler().fit(self.experts.scores(Xs, D, E))
            self.meta = LogisticRegression(max_iter=1000).fit(self.scaler.transform(Sv).mean(1, keepdims=True), df_val["label"].values)
        # ---- CCA: abstention threshold on validation
        pv = self._proba(df_val, views_val)
        conf = np.abs(pv - 0.5); err = ((pv >= 0.5).astype(int) != df_val["label"].values)
        order = np.argsort(-conf); risk = np.cumsum(err[order]) / np.arange(1, len(order) + 1)
        ok = np.where(risk <= c.target_risk)[0]
        self.tau = float(conf[order][ok.max()]) if len(ok) else 0.5
        return self

    def _scores(self, df, views):
        return self.experts.scores(views["text_sparse"].tocsr(), self.dense_view(df, views), views.get("emb"))

    def _proba(self, df, views, S=None, nov=None):
        S = self._scores(df, views) if S is None else S
        if self.cfg.stacking == "mean":
            return self.meta.predict_proba(self.scaler.transform(S).mean(1, keepdims=True))[:, 1]
        nov = _novelty(self._nov_space(views), self.nstats, self.cfg.knn_k) if nov is None else nov
        return self.meta.predict_proba(self._meta_X(S, nov))[:, 1]

    def predict(self, df, views) -> dict:
        S = self._scores(df, views)
        nov = _novelty(self._nov_space(views), self.nstats, self.cfg.knn_k)
        p = self._proba(df, views, S, nov)
        out = {"p": p, "abstain": (np.abs(p - 0.5) < self.tau).astype(int), "novelty": nov}
        for j, e in enumerate(self.active):
            out[f"s_{e}"] = S[:, j]
        return out

    def gate_weights(self) -> dict:
        if self.cfg.stacking == "mean":
            return {}
        w = self.meta.coef_.ravel().tolist(); k = len(self.active)
        out = dict(zip(self.active, w[:k]))
        if self.cfg.stacking == "ncs":
            out["novelty"] = w[k]
            out.update({f"{e}*novelty": v for e, v in zip(self.active, w[k + 1:])})
        out["_novelty_kind"] = self.nkind
        return out

    def n_params(self) -> int:
        n = 0
        for e, m in self.experts.m.items():
            n += int(getattr(m, "coef_", np.zeros(0)).size) + (int(m.feature_log_prob_.size) if hasattr(m, "feature_log_prob_") else 0)
        return n + len(self.cfg.experts) + 1
