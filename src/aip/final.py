"""Final models (seed 0, full training year) used for figures and the website export."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import config as C
from .early_warning import ProfileFeaturizer, feature_matrix
from .features import build_oulad
from .profiles import fit_som, name_profiles, som_cells


def chosen_c(default: int = 4) -> int:
    f = C.RESULTS / "e1_choice.json"
    return json.loads(f.read_text())["c"] if f.exists() else default


@dataclass
class FinalModel:
    week: int
    train: pd.DataFrame
    test: pd.DataFrame
    featurizer: ProfileFeaturizer
    names: list[str]
    logreg: LogisticRegression
    feature_names: list[str]

    def parts(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        return self.featurizer.transform(df)

    def risk(self, df: pd.DataFrame) -> np.ndarray:
        return self.logreg.predict_proba(feature_matrix(self.parts(df), "C"))[:, 1]


def fit_final(week: int, c: int | None = None, seed: int = 0) -> FinalModel:
    c = c or chosen_c()
    df = build_oulad(week)
    train = df[df.split == "train"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    f = ProfileFeaturizer(C.OULAD_PROFILE_FEATURES, C.OULAD_LOG_FEATURES, C.OULAD_BACKGROUND, c, C.FCM_M, seed)
    f.fit(train)
    names = name_profiles(f.fcm_.cluster_centers_, C.OULAD_PROFILE_FEATURES)
    # Logistic regression on feature set C: the interpretable model that runs in the browser.
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    lr.fit(feature_matrix(f.transform(train), "C"), train["at_risk"])
    return FinalModel(week, train, test, f, names, lr, f.feature_names("C"))


def profile_summary(fm: FinalModel, df: pd.DataFrame) -> pd.DataFrame:
    """Mean raw features, size and outcome rate per profile (hard assignment by max membership)."""
    U = fm.parts(df)["U"]
    lab = U.argmax(axis=1)
    g = df.assign(profile=[fm.names[i] for i in lab])
    out = g.groupby("profile")[C.OULAD_PROFILE_FEATURES].mean()
    out["n"] = g.groupby("profile").size()
    out["share"] = out["n"] / len(g)
    out["at_risk_rate"] = g.groupby("profile")["at_risk"].mean()
    out["mean_max_membership"] = pd.Series(U.max(axis=1), index=g.index).groupby(g["profile"]).mean()
    return out.reindex(fm.names)


def som_summary(fm: FinalModel, size: int = 10, min_count: int = 10) -> dict:
    """SOM class map: counts, dominant profile, U-matrix and averages (suppressed below min_count)."""
    Z = fm.parts(fm.train)["Z"]
    U = fm.parts(fm.train)["U"]
    som = fit_som(Z, size=size, seed=0)
    cells = som_cells(som, Z)
    counts = np.zeros((size, size), int)
    member = np.zeros((size, size, len(fm.names)))
    risk = np.zeros((size, size))
    for (i, j), u, y in zip(cells, U, fm.train["at_risk"].to_numpy(), strict=True):
        counts[i, j] += 1
        member[i, j] += u
        risk[i, j] += y
    grid = []
    raw = fm.train[C.OULAD_PROFILE_FEATURES].to_numpy(float)
    for i in range(size):
        for j in range(size):
            n = int(counts[i, j])
            cell = {"row": i, "col": j, "count": n}
            if n >= min_count:
                mask = (cells[:, 0] == i) & (cells[:, 1] == j)
                means = np.nanmean(raw[mask], axis=0)
                cell.update({
                    "dominant": fm.names[int(member[i, j].argmax())],
                    "memberships": (member[i, j] / n).round(3).tolist(),
                    "at_risk_rate": round(risk[i, j] / n, 3),
                    "averages": {k: round(float(v), 2) for k, v in zip(C.OULAD_PROFILE_FEATURES, means, strict=True)},
                })
            grid.append(cell)
    return {"size": size, "min_count": min_count, "u_matrix": som.distance_map().round(4).tolist(), "cells": grid}
