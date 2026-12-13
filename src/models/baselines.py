"""Phase F - classical and shallow-neural baselines (scikit-learn, CPU).

All baselines see exactly the same fold, the same train-only fitted representations and output P(phishing).
LightGBM / XGBoost are used when installed; otherwise scikit-learn HistGradientBoosting is used and the
substitution is recorded in the run log (never silently).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

from src.features.multiview import text_of


def _gbm(seed: int):
    try:
        import lightgbm as lgb  # type: ignore

        return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=seed,
                                  verbose=-1), "lightgbm"
    except ImportError:
        try:
            import xgboost as xgb  # type: ignore

            return xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, random_state=seed,
                                     tree_method="hist", eval_metric="logloss"), "xgboost"
        except ImportError:
            return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed), \
                "sklearn_hist_gbm (LightGBM/XGBoost not installed)"


def dense_stack(views: dict) -> np.ndarray:
    return np.hstack([views["text"][0], views["struct"][0], views["url"][0], views["meta"][0],
                      np.column_stack([views["url"][1], views["meta"][1]])])


class Baseline:
    """Uniform wrapper: fit(df_train, views_train, y) / predict_proba(df, views)."""

    def __init__(self, name: str, seed: int, n_jobs: int = -1):
        self.name, self.seed, self.n_jobs, self.backend = name, seed, n_jobs, name
        self.vec = None

    def fit(self, df, views, y):
        n, s = self.name, self.seed
        if n == "mnb":
            self.m = MultinomialNB(alpha=0.1).fit(views["text_sparse"], y)
        elif n == "logreg":
            self.m = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced", random_state=s).fit(views["text_sparse"], y)
        elif n == "linsvm":
            self.m = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=s), cv=3,
                                            method="sigmoid").fit(views["text_sparse"], y)
        elif n in ("tfidf_word", "tfidf_char"):
            self.vec = (TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000)
                        if n == "tfidf_word" else
                        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
                                        max_features=200000))
            X = self.vec.fit_transform(text_of(df))
            self.m = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced", random_state=s).fit(X, y)
        elif n == "rf":
            self.m = RandomForestClassifier(n_estimators=300, n_jobs=self.n_jobs, class_weight="balanced_subsample",
                                            random_state=s).fit(dense_stack(views), y)
        elif n == "gbm":
            self.m, self.backend = _gbm(s)
            self.m.fit(dense_stack(views), y)
        elif n == "mlp":
            es = int(min(np.bincount(np.asarray(y, int), minlength=2))) >= 20   # early stopping needs both classes in its split
            self.m = MLPClassifier(hidden_layer_sizes=(256, 64), early_stopping=es, max_iter=200,
                                   random_state=s).fit(dense_stack(views), y)
        else:
            raise ValueError(n)
        return self

    def predict_proba(self, df, views) -> np.ndarray:
        n = self.name
        if n in ("mnb", "logreg", "linsvm"):
            X = views["text_sparse"]
        elif n in ("tfidf_word", "tfidf_char"):
            X = self.vec.transform(text_of(df))
        else:
            X = dense_stack(views)
        return self.m.predict_proba(X)[:, 1]

    def n_params(self) -> int | None:
        m = getattr(self.m, "estimator", self.m)
        if hasattr(m, "coef_"):
            return int(np.prod(m.coef_.shape) + np.size(getattr(m, "intercept_", 0)))
        if hasattr(m, "feature_log_prob_"):
            return int(m.feature_log_prob_.size)
        if hasattr(m, "coefs_"):
            return int(sum(w.size for w in m.coefs_) + sum(b.size for b in m.intercepts_))
        if hasattr(self.m, "calibrated_classifiers_"):
            c = self.m.calibrated_classifiers_[0].estimator
            return int(c.coef_.size + 1) * len(self.m.calibrated_classifiers_)
        return None  # tree ensembles: reported as node counts elsewhere


def text_only_logreg(Xs: sp.csr_matrix, y: np.ndarray, seed: int) -> LogisticRegression:
    return LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced", random_state=seed).fit(Xs, y)
