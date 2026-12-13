"""Layer 3: transparent instruction recommender.

There is no dataset of "which instruction worked for whom", so this is a
readable scoring rule, not a trained model:

    score(card) = sum_p u_p * relevance[card, p]            (fuzzy profile blend)
                + risk bonus      (cards tagged high_risk, when risk > threshold)
                + weak-skill bonus (cards tagged skill_practice)
                + assignment bonuses (difficulty, type, deadline)
                + signal bonuses   (late, falling activity, low score, outlier)

The same rule is implemented in ``site/src/lib/recommend.ts``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import config as C

TYPE_LABEL = {"TMA": "tutor-marked assignment", "CMA": "computer-marked quiz", "Exam": "exam coming up"}


@dataclass
class Library:
    cards: list[dict]
    relevance: dict[str, dict[str, float]]
    rules: dict

    @property
    def profiles(self) -> list[str]:
        return list(next(iter(self.relevance.values())).keys())


def load_library(folder: Path = C.INSTRUCTIONS) -> Library:
    cards = yaml.safe_load((folder / "cards.yaml").read_text())
    with open(folder / "relevance.csv") as f:
        relevance = {r.pop("card_id"): {k: float(v) for k, v in r.items()} for r in csv.DictReader(f)}
    rules = yaml.safe_load((folder / "rules.yaml").read_text())
    missing = {c["id"] for c in cards} - set(relevance)
    if missing:
        raise ValueError(f"cards without a relevance row: {sorted(missing)}")
    return Library(cards, relevance, rules)


def _pct(x: float) -> str:
    return f"{round(x * 100)}%"


def _signal_text(name: str, v: float) -> str:
    return {
        "late": f"{v:.1f} days late on average",
        "falling": "activity falling over recent weeks",
        "low_activity": f"only {v:.1f} active days a week",
        "low_score": f"mean score {round(v)} so far",
        "outlier": "fits no profile well",
    }.get(name, name)


def _passes(v: float, op: str, threshold: float) -> bool:
    return {">=": v >= threshold, "<=": v <= threshold, "<": v < threshold, ">": v > threshold}[op]


def recommend(
    lib: Library,
    memberships: dict[str, float],
    risk: float,
    signals: dict[str, float] | None = None,
    assignment: dict | None = None,
    skill_group: dict | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """Rank instruction cards for one student (or a class average).

    memberships: profile name -> membership (sums to 1)
    risk:        predicted probability of fail or withdraw
    signals:     raw inputs used by rules.signals (e.g. mean_days_late, click_slope, ...)
    assignment:  {"type": "TMA"|"CMA"|"Exam", "difficulty": "easy"|"medium"|"hard", "due_days": int}
    skill_group: {"name": str, "accuracy": float, "overall_accuracy": float}
    """
    rules = lib.rules
    signals = signals or {}
    assignment = assignment or {}
    top_k = top_k or rules.get("top_k", 5)

    # Bonuses that depend only on inputs, keyed by need tag: tag -> list of (value, reason).
    tag_bonus: dict[str, list[tuple[float, str]]] = {}

    def add(tag: str, value: float, reason: str) -> None:
        if value > 0:
            tag_bonus.setdefault(tag, []).append((value, reason))

    r = rules["risk"]
    if risk > r["threshold"]:
        scale = (risk - r["threshold"]) / (1 - r["threshold"])
        for t in r["tags"]:
            add(t, r["bonus"] * scale, f"predicted risk is {_pct(risk)}")

    if skill_group:
        err = 1 - skill_group["accuracy"]
        overall_err = max(1 - skill_group["overall_accuracy"], 1e-6)
        weakness = min(max(err / overall_err, 0.0), 2.0) / 2
        for t in rules["weak_skill"]["tags"]:
            add(t, rules["weak_skill"]["bonus"] * weakness,
                f"{skill_group['name']} has {_pct(skill_group['accuracy'])} first-try accuracy")

    a = rules["assignment"]
    diff = assignment.get("difficulty")
    for t, v in (a["difficulty"].get(diff) or {}).items():
        add(t, v, f"{diff} assignment")
    typ = assignment.get("type")
    for t, v in (a["type"].get(typ) or {}).items():
        add(t, v, TYPE_LABEL.get(typ, str(typ)))
    due = assignment.get("due_days")
    if due is not None and due <= a["due_soon"]["days"]:
        for t, v in a["due_soon"]["tags"].items():
            add(t, v, f"deadline in {due} day{'s' if due != 1 else ''}")

    for name, s in rules["signals"].items():
        v = signals.get(s["feature"])
        if v is not None and _passes(float(v), s["op"], s["value"]):
            for t, w in s["tags"].items():
                add(t, w, _signal_text(name, float(v)))

    out = []
    w = rules.get("profile_weight", 1.0)
    for order, card in enumerate(lib.cards):
        parts: list[tuple[float, str]] = []
        rel = lib.relevance[card["id"]]
        prof = [(memberships.get(p, 0.0) * rel.get(p, 0.0) * w, p) for p in memberships]
        prof_total = sum(v for v, _ in prof)
        if prof_total > 0:
            v_best, p_best = max(prof, key=lambda x: (x[0], -list(memberships).index(x[1])))
            parts.append((prof_total, f"{_pct(memberships[p_best])} {p_best}"))
        for t in card["needs"]:
            parts.extend(tag_bonus.get(t, []))
        score = sum(v for v, _ in parts)
        reasons = []
        for _, txt in sorted(parts, key=lambda x: -x[0]):
            if txt not in reasons:
                reasons.append(txt)
        title = card["title"].replace("{skill_group}", skill_group["name"] if skill_group else "this skill")
        out.append({
            "id": card["id"], "title": title, "detail": card["detail"], "principle": card["principle"],
            "score": round(score, 6), "reason": "; ".join(reasons[:2]), "_order": order,
        })
    out.sort(key=lambda c: (-c["score"], c["_order"]))
    for c in out:
        del c["_order"]
    return out[:top_k]
