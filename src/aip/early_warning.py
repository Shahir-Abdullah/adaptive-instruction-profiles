"""Layer 2: supervised early warning with and without profile features.

Feature sets (the core experiment):
    A  Stage 0 features (behaviour + background)
    B  A + K-means profile (one-hot)
    C  A + Fuzzy C-means memberships
    D  C + DBSCAN outlier flag

Leakage rule: the scaler and every clustering model are fitted on training rows only.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from .evaluate import classification_metrics, tune_threshold
from .features import Preprocessor
from .profiles import DBSCANOutliers, fit_dbscan, fit_fcm, fit_kmeans

FEATURE_SETS = ("A", "B", "C", "D")
MODELS = ("logreg", "random_forest", "lightgbm")


def make_model(name: str, seed: int):
    if name == "logreg":
        return LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        )
    if name == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, class_weight="balanced", random_state=seed, verbose=-1,
        )
    raise ValueError(name)


@dataclass
class ProfileFeaturizer:
    """Everything Layer 1 learns from the training rows, applied unchanged to new rows."""

    profile_cols: list[str]
    log_cols: list[str]
    background_cols: list[str]
    n_profiles: int
    m: float
    seed: int

    def fit(self, train: pd.DataFrame) -> ProfileFeaturizer:
        self.pre_ = Preprocessor(self.profile_cols, self.log_cols).fit(train)
        self.bg_ = Preprocessor(self.background_cols).fit(train)
        Z = self.pre_.transform(train)
        self.kmeans_ = fit_kmeans(Z, self.n_profiles, self.seed)
        self.fcm_ = fit_fcm(Z, self.n_profiles, self.seed, self.m)
        self.dbscan_: DBSCANOutliers = fit_dbscan(Z, self.seed)
        return self

    def transform(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        Z = self.pre_.transform(df)
        return {
            "Z": Z,
            "bg": self.bg_.transform(df),
            "onehot": np.eye(self.n_profiles)[self.kmeans_.predict(Z)],
            "U": self.fcm_.predict_proba(Z),
            "outlier": self.dbscan_.is_outlier(Z).astype(float)[:, None],
        }

    def feature_names(self, fset: str) -> list[str]:
        names = list(self.profile_cols) + list(self.background_cols)
        if fset == "B":
            names += [f"kmeans_{i}" for i in range(self.n_profiles)]
        if fset in ("C", "D"):
            names += [f"fcm_u{i}" for i in range(self.n_profiles)]
        if fset == "D":
            names += ["outlier"]
        return names


def feature_matrix(parts: dict[str, np.ndarray], fset: str) -> np.ndarray:
    blocks = [parts["Z"], parts["bg"]]
    if fset == "B":
        blocks.append(parts["onehot"])
    if fset in ("C", "D"):
        blocks.append(parts["U"])
    if fset == "D":
        blocks.append(parts["outlier"])
    return np.hstack(blocks)


@dataclass
class RunOutput:
    rows: list[dict]
    predictions: dict  # (fset, model) -> (p_test, threshold)
    featurizer: ProfileFeaturizer
    fitted: dict  # (fset, model) -> fitted estimator


def run_split(train: pd.DataFrame, test: pd.DataFrame, featurizer: ProfileFeaturizer,
              models=MODELS, feature_sets=FEATURE_SETS, seed: int = 0, keep_models: bool = False) -> RunOutput:
    """Fit Layer 1 on train, then every (feature set x model); tune the threshold on a validation slice."""
    featurizer.fit(train)
    tr_parts, te_parts = featurizer.transform(train), featurizer.transform(test)
    y_tr, y_te = train["at_risk"].to_numpy(), test["at_risk"].to_numpy()
    fit_idx, val_idx = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y_tr, random_state=seed)
    rows, preds, fitted = [], {}, {}
    for fset in feature_sets:
        X_tr, X_te = feature_matrix(tr_parts, fset), feature_matrix(te_parts, fset)
        for name in models:
            model = make_model(name, seed).fit(X_tr[fit_idx], y_tr[fit_idx])
            thr = tune_threshold(y_tr[val_idx], model.predict_proba(X_tr[val_idx])[:, 1])
            p = model.predict_proba(X_te)[:, 1]
            m = classification_metrics(y_te, p, thr)
            rows.append({"feature_set": fset, "model": name, "seed": seed, "threshold": thr,
                         "n_train": len(train), "n_test": len(test), **m})
            preds[(fset, name)] = (p, thr)
            if keep_models:
                fitted[(fset, name)] = model
    return RunOutput(rows, preds, featurizer, fitted)


def feature_importance(model, names: list[str]) -> pd.DataFrame:
    if hasattr(model, "coef_"):
        imp = model.coef_[0]
    else:
        imp = model.feature_importances_
    return (pd.DataFrame({"feature": names, "importance": imp})
            .assign(abs_importance=lambda d: d.importance.abs())
            .sort_values("abs_importance", ascending=False))
