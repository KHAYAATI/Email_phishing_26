"""Module 1 - Provenance Graph Intelligence (PGI).

Heterogeneous graph  G = (V, E)
  V = emails ∪ sources ∪ registered domains ∪ near-duplicate templates ∪ campaign families ∪ collection periods
  E = belongs_to(email, source), links_to(email, domain), instance_of(email, template),
      member_of(email, campaign), collected_during(email, period), similar_to(email, email)   [kNN, train side only]

Leakage rules (enforced in code, unit-tested):
  R1  label information flows only from TRAIN emails; train-side evidence is computed out-of-fold (group K-fold)
  R2  source and period nodes are provenance-only: they are used for auditing / nuisance modelling (CAD), never
      as predictive evidence (they would re-introduce the dataset-identity confound)
  R3  structure counts (template / campaign / domain degree) are computed on the TRAIN pool only (inductive)
  R4  campaigns never cross train/test (group split), so campaign evidence for test e-mails is empty by design

Graph evidence vector per e-mail (inductive, smoothed with a Beta(1,1) prior):
  g = [kNN phishing rate, mean kNN similarity, domain phishing rate, log domain support,
       log template size (train), log campaign size (train), has-domain flag]
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors

from src.leakage.audit import _URL, registered_domain


def email_domains(df: pd.DataFrame) -> list[set]:
    return [{registered_domain(u) for u in _URL.findall(b or "")} for b in df["body"].fillna("")]


class PGI:
    def __init__(self, k: int = 15, knn_dim: int = 64, max_ref: int = 50000, seed: int = 0):
        self.k, self.knn_dim, self.max_ref, self.seed = k, knn_dim, max_ref, seed

    # ---- reference statistics built from a set of LABELLED train rows ---------------------------------
    def _build_ref(self, Z, y, doms, tmpl, camp):
        rng = np.random.RandomState(self.seed)
        idx = np.arange(len(y)) if len(y) <= self.max_ref else rng.choice(len(y), self.max_ref, replace=False)
        Zr = Z[idx, : self.knn_dim]
        Zr = Zr / (np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-9)
        nn = NearestNeighbors(n_neighbors=min(self.k, len(idx)), metric="cosine", algorithm="brute").fit(Zr)
        dpos, dcnt = {}, {}
        for s, lab in zip(doms, y):
            for d in s:
                dcnt[d] = dcnt.get(d, 0) + 1
                dpos[d] = dpos.get(d, 0) + int(lab)
        return {"nn": nn, "y_ref": y[idx], "dpos": dpos, "dcnt": dcnt,
                "tsize": pd.Series(tmpl).value_counts().to_dict(), "csize": pd.Series(camp).value_counts().to_dict()}

    def _evidence(self, ref, Z, doms, tmpl, camp):
        Zq = Z[:, : self.knn_dim]
        Zq = Zq / (np.linalg.norm(Zq, axis=1, keepdims=True) + 1e-9)
        dist, nb = ref["nn"].kneighbors(Zq)
        sim = 1 - dist
        knn_rate = (ref["y_ref"][nb].sum(1) + 1) / (nb.shape[1] + 2)
        out = []
        for i, s in enumerate(doms):
            pos = sum(ref["dpos"].get(d, 0) for d in s); cnt = sum(ref["dcnt"].get(d, 0) for d in s)
            out.append([knn_rate[i], sim[i].mean(), (pos + 1) / (cnt + 2), np.log1p(cnt),
                        np.log1p(ref["tsize"].get(tmpl[i], 0)), np.log1p(ref["csize"].get(camp[i], 0)),
                        float(len(s) > 0)])
        return np.asarray(out, float)

    def fit(self, df_tr: pd.DataFrame, Z_tr: np.ndarray, y_tr: np.ndarray, n_folds: int = 5):
        doms = email_domains(df_tr)
        tmpl = df_tr["near_dup_cluster"].values if "near_dup_cluster" in df_tr else np.arange(len(df_tr))
        camp = df_tr["campaign_id"].values if "campaign_id" in df_tr else np.arange(len(df_tr))
        # R1: out-of-fold evidence for train rows (no row sees its own label or its campaign's labels)
        G = np.zeros((len(df_tr), 7))
        gkf = GroupKFold(n_splits=min(n_folds, max(2, len(np.unique(camp)))))
        for a, b in gkf.split(Z_tr, y_tr, groups=camp):
            ref = self._build_ref(Z_tr[a], y_tr[a], [doms[i] for i in a], tmpl[a], camp[a])
            G[b] = self._evidence(ref, Z_tr[b], [doms[i] for i in b], tmpl[b], camp[b])
        self.G_train_oof = G
        self.ref = self._build_ref(Z_tr, y_tr, doms, tmpl, camp)
        return self

    def transform(self, df: pd.DataFrame, Z: np.ndarray) -> np.ndarray:
        doms = email_domains(df)
        tmpl = df["near_dup_cluster"].values if "near_dup_cluster" in df else np.full(len(df), -1)
        camp = df["campaign_id"].values if "campaign_id" in df else np.full(len(df), -1)
        return self._evidence(self.ref, Z, doms, tmpl, camp)


def graph_summary(df: pd.DataFrame) -> dict:
    """Size of the heterogeneous provenance graph (for the paper's dataset section)."""
    doms = email_domains(df)
    years = pd.to_datetime(df.get("date"), errors="coerce", utc=True).dt.year if "date" in df else pd.Series(dtype=float)
    return {
        "email_nodes": len(df), "source_nodes": int(df["source"].nunique()),
        "domain_nodes": len(set().union(*doms)) if doms else 0,
        "template_nodes": int(df["near_dup_cluster"].nunique()) if "near_dup_cluster" in df else None,
        "campaign_nodes": int(df["campaign_id"].nunique()) if "campaign_id" in df else None,
        "period_nodes": int(years.nunique()) if len(years) else 0,
        "email_domain_edges": int(sum(len(s) for s in doms)),
    }
