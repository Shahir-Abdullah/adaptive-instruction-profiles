"""Stage 0: cutoff-week features.

OULAD features use only rows dated strictly *before* the cutoff day, which is what
makes the warning "early" and prevents leakage from the future. The ~10.6M click
rows are aggregated with DuckDB straight from the CSV, so they never sit in memory
as a pandas frame.

Also includes the preprocessing transformer (log1p -> median impute -> z-score),
which is always fitted on training rows only.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config as C

ACTIVITY_GROUPS = {
    "quiz": ("quiz", "externalquiz", "questionnaire"),
    "forum": ("forumng", "oucollaborate", "ouwiki", "ouelluminate"),
    "content": (
        "oucontent", "subpage", "page", "url", "glossary", "dataplus", "dualpane",
        "htmlactivity", "repeatactivity", "sharedsubpage", "folder",
    ),
    "resource": ("resource",),
}
EDUCATION_ORDER = {
    "No Formal quals": 0,
    "Lower Than A Level": 1,
    "A Level or Equivalent": 2,
    "HE Qualification": 3,
    "Post Graduate Qualification": 4,
}
KEYS = ["code_module", "code_presentation", "id_student"]


# ---------------------------------------------------------------------------
# OULAD
# ---------------------------------------------------------------------------

def _csv(name: str) -> str:
    return f"read_csv_auto('{(C.OULAD_DIR / name).as_posix()}', nullstr='?', header=true)"


def _daily_vle_table(con: duckdb.DuckDBPyConnection) -> None:
    """Collapse studentVle into one row per student x day x activity group (cached as parquet)."""
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    cache = C.DATA_PROCESSED / "vle_daily.parquet"
    if not cache.exists():
        case = " ".join(
            f"WHEN v.activity_type IN ({', '.join(repr(a) for a in acts)}) THEN '{grp}'"
            for grp, acts in ACTIVITY_GROUPS.items()
        )
        con.execute(f"""
            COPY (
                SELECT s.code_module, s.code_presentation, s.id_student, s.date,
                       CASE {case} ELSE 'other' END AS grp,
                       SUM(s.sum_click) AS clicks
                FROM {_csv('studentVle.csv')} s
                JOIN {_csv('vle.csv')} v USING (id_site, code_module, code_presentation)
                GROUP BY ALL
            ) TO '{cache.as_posix()}' (FORMAT PARQUET)
        """)
    con.execute(f"CREATE OR REPLACE VIEW vle_daily AS SELECT * FROM '{cache.as_posix()}'")


def _slope(y: np.ndarray) -> np.ndarray:
    """Least-squares slope of each row of y against 0..k-1."""
    k = y.shape[1]
    if k < 2:
        return np.zeros(len(y))
    x = np.arange(k) - (k - 1) / 2
    return (y * x).sum(axis=1) / (x**2).sum()


def build_oulad(week: int, use_cache: bool = True) -> pd.DataFrame:
    """One row per (module, presentation, student) still registered at the cutoff day.

    Columns: KEYS, profile features, background features, fairness attributes,
    ``at_risk`` (Fail/Withdrawn = 1), ``final_result``, ``split`` (train=2013, test=2014).
    """
    cache = C.DATA_PROCESSED / f"oulad_w{week}.csv"
    if use_cache and cache.exists():
        return pd.read_csv(cache)
    day = C.cutoff_day(week)
    con = duckdb.connect()
    _daily_vle_table(con)

    info = con.sql(f"""
        SELECT i.*, r.date_unregistration
        FROM {_csv('studentInfo.csv')} i
        LEFT JOIN {_csv('studentRegistration.csv')} r USING (code_module, code_presentation, id_student)
    """).df()
    # Students who already left before the cutoff are known outcomes, not predictions.
    info = info[~(info["date_unregistration"].notna() & (info["date_unregistration"] < day))].copy()

    # -- Engagement --------------------------------------------------------
    eng = con.sql(f"""
        SELECT code_module, code_presentation, id_student,
               SUM(clicks) AS total_clicks,
               COUNT(DISTINCT date) AS active_days,
               SUM(CASE WHEN grp='quiz' THEN clicks ELSE 0 END) AS clicks_quiz,
               SUM(CASE WHEN grp='forum' THEN clicks ELSE 0 END) AS clicks_forum,
               SUM(CASE WHEN grp='content' THEN clicks ELSE 0 END) AS clicks_content,
               SUM(CASE WHEN grp='resource' THEN clicks ELSE 0 END) AS clicks_resource,
               {day} - MAX(date) AS days_since_last,
               SUM(CASE WHEN date >= 0 AND date < {day / 2} THEN clicks ELSE 0 END) AS first_half,
               SUM(CASE WHEN date >= {day / 2} THEN clicks ELSE 0 END) AS second_half
        FROM vle_daily WHERE date < {day}
        GROUP BY ALL
    """).df()
    weekly = con.sql(f"""
        SELECT code_module, code_presentation, id_student, CAST(FLOOR(date / 7) AS INT) AS wk,
               SUM(clicks) AS clicks
        FROM vle_daily WHERE date >= 0 AND date < {day}
        GROUP BY ALL
    """).df()
    wide = weekly.pivot_table(index=KEYS, columns="wk", values="clicks", fill_value=0)
    wide = wide.reindex(columns=range(week), fill_value=0)
    slopes = pd.DataFrame({"click_slope": _slope(np.log1p(wide.to_numpy(float)))}, index=wide.index)

    # -- Performance -------------------------------------------------------
    sa = con.sql(f"""
        SELECT a.code_module, a.code_presentation, s.id_student, s.score,
               s.date_submitted, a.date AS due
        FROM {_csv('studentAssessment.csv')} s
        JOIN {_csv('assessments.csv')} a USING (id_assessment)
        WHERE s.date_submitted < {day} AND s.is_banked = 0
    """).df()
    sa["late"] = (sa["date_submitted"] - sa["due"]).clip(lower=0)
    sa["failed"] = (sa["score"] < 40).astype(int)
    sa = sa.sort_values("date_submitted")
    perf = sa.groupby(KEYS).agg(
        mean_score=("score", "mean"),
        n_submitted=("score", "size"),
        n_failed=("failed", "sum"),
        mean_days_late=("late", "mean"),
    )

    def score_slope(s: pd.Series) -> float:
        s = s.dropna().to_numpy(float)
        return float(_slope(s[None, :])[0]) if len(s) >= 2 else 0.0

    perf["score_slope"] = sa.groupby(KEYS)["score"].apply(score_slope)

    # -- Assemble ----------------------------------------------------------
    df = info.merge(eng, on=KEYS, how="left").merge(perf.reset_index(), on=KEYS, how="left")
    df = df.merge(slopes.reset_index(), on=KEYS, how="left")
    zero_fill = [
        "total_clicks", "active_days", "clicks_quiz", "clicks_forum", "clicks_content",
        "clicks_resource", "first_half", "second_half", "n_submitted", "n_failed",
        "mean_days_late", "score_slope", "click_slope",
    ]
    df[zero_fill] = df[zero_fill].fillna(0)
    df["days_since_last"] = df["days_since_last"].fillna(day + 30).clip(upper=day + 30)
    df["click_half_change"] = np.log1p(df["second_half"]) - np.log1p(df["first_half"])
    # mean_score stays NaN when nothing was submitted yet; the preprocessor imputes it from training data.
    df["highest_education"] = df["highest_education"].map(EDUCATION_ORDER).fillna(1)
    df["at_risk"] = df["final_result"].isin(C.AT_RISK_RESULTS).astype(int)
    df["split"] = np.where(df["code_presentation"].str.startswith(C.TRAIN_YEAR), "train", "test")
    df["cutoff_week"] = week

    cols = (
        KEYS + C.OULAD_PROFILE_FEATURES + C.OULAD_BACKGROUND + C.OULAD_FAIRNESS
        + ["final_result", "at_risk", "split", "cutoff_week"]
    )
    df = df[cols].reset_index(drop=True)
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def oulad_weekly_clicks(n_weeks: int = 39) -> pd.DataFrame:
    """Whole-course weekly clicks per student (for the engagement-over-time chart only)."""
    con = duckdb.connect()
    _daily_vle_table(con)
    weekly = con.sql(f"""
        SELECT code_module, code_presentation, id_student, CAST(FLOOR(date / 7) AS INT) AS wk,
               SUM(clicks) AS clicks
        FROM vle_daily WHERE date >= 0 AND date < {7 * n_weeks}
        GROUP BY ALL
    """).df()
    wide = weekly.pivot_table(index=KEYS, columns="wk", values="clicks", fill_value=0)
    return wide.reindex(columns=range(n_weeks), fill_value=0)


# ---------------------------------------------------------------------------
# UCI Student Performance
# ---------------------------------------------------------------------------

def build_uci(file: str = "student-por.csv") -> pd.DataFrame:
    df = pd.read_csv(C.UCI_DIR / file, sep=";")
    for col in df.columns:
        if df[col].dtype == object and set(df[col].unique()) <= {"yes", "no"}:
            df[col] = (df[col] == "yes").astype(int)
    df["G1"] = pd.to_numeric(df["G1"])
    df["at_risk"] = (df["G3"] < 10).astype(int)
    df["id_student"] = np.arange(len(df))
    return df


# ---------------------------------------------------------------------------
# Preprocessing (fit on training rows only)
# ---------------------------------------------------------------------------

class Preprocessor(BaseEstimator, TransformerMixin):
    """log1p on skewed columns -> median imputation -> z-score.

    Plain NumPy so the same three steps are easy to repeat in TypeScript.
    """

    def __init__(self, columns: list[str], log_columns: list[str] | None = None):
        self.columns = columns
        self.log_columns = log_columns or []

    def _raw(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.columns].to_numpy(float).copy()
        for j, col in enumerate(self.columns):
            if col in self.log_columns:
                X[:, j] = np.log1p(np.clip(X[:, j], 0, None))
        return X

    def fit(self, df: pd.DataFrame, y=None):
        X = self._raw(df)
        self.median_ = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), self.median_, X)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = self._raw(df)
        X = np.where(np.isnan(X), self.median_, X)
        return (X - self.mean_) / self.scale_

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Back to raw units (undoes the z-score and log1p)."""
        X = np.asarray(Z) * self.scale_ + self.mean_
        X = X.copy()
        for j, col in enumerate(self.columns):
            if col in self.log_columns:
                X[..., j] = np.expm1(X[..., j])
        return X
