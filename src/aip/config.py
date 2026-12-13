"""Paths and experiment constants shared by every module."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
INSTRUCTIONS = ROOT / "instructions"
SITE_PUBLIC = ROOT / "site" / "public"

OULAD_DIR = DATA_RAW / "oulad"
UCI_DIR = DATA_RAW / "uci"
ASSIST_FILE = DATA_RAW / "assistments" / "skill_builder_data_corrected.csv"

# Cutoff weeks -> cutoff day. Every feature only uses data dated strictly before the cutoff day.
CUTOFF_WEEKS = (2, 4, 6)


def cutoff_day(week: int) -> int:
    return 7 * week


SEEDS = (0, 1, 2, 3, 4)
N_BOOTSTRAP = 1000
N_STABILITY = 20
C_RANGE = tuple(range(3, 9))  # number of profiles tried in E1
# The plan suggested m = 2, but in 14-D standardised space m = 2 drives memberships towards
# uniform and centres collapse (Xie-Beni explodes); E1 sweeps M_RANGE and m = 1.5 is used.
FCM_M = 1.5
M_RANGE = (1.3, 1.5, 2.0)

# OULAD final_result values that count as "at risk".
AT_RISK_RESULTS = ("Fail", "Withdrawn")
TRAIN_YEAR, TEST_YEAR = "2013", "2014"

# Layer 1 (behaviour only) and Layer 2 background features for OULAD.
PERFORMANCE = ["mean_score", "n_submitted", "n_failed", "mean_days_late"]
ENGAGEMENT = [
    "total_clicks",
    "active_days",
    "clicks_quiz",
    "clicks_forum",
    "clicks_content",
    "clicks_resource",
    "days_since_last",
]
PROGRESS = ["click_slope", "score_slope", "click_half_change"]
OULAD_PROFILE_FEATURES = PERFORMANCE + ENGAGEMENT + PROGRESS
OULAD_BACKGROUND = ["num_of_prev_attempts", "studied_credits", "highest_education"]
# Heavily skewed counts get log1p before standardising.
OULAD_LOG_FEATURES = ["total_clicks", "clicks_quiz", "clicks_forum", "clicks_content", "clicks_resource"]
OULAD_FAIRNESS = ["gender", "age_band", "disability"]

# UCI Student Performance (Portuguese course).
UCI_PROFILE_FEATURES = ["studytime", "failures", "absences", "G1"]
UCI_LOG_FEATURES = ["absences"]
UCI_BACKGROUND = [
    "age", "Medu", "Fedu", "traveltime", "schoolsup", "famsup", "paid", "higher",
    "internet", "famrel", "freetime", "goout", "Dalc", "Walc", "health",
]
UCI_FAIRNESS = ["sex", "address"]

# ASSISTments filtering for the student x skill matrix.
MIN_SKILL_ANSWERS = 200
MIN_STUDENT_SKILLS = 10
