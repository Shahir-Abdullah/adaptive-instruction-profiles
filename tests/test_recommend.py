import pytest

from aip.recommend import load_library, recommend


@pytest.fixture(scope="module")
def lib():
    return load_library()


def pure(lib, name):
    return {p: float(p == name) for p in lib.profiles}


def test_library_is_complete(lib):
    assert 20 <= len(lib.cards) <= 30
    assert len({c["id"] for c in lib.cards}) == len(lib.cards)
    for row in lib.relevance.values():
        assert all(0 <= v <= 3 for v in row.values())


def test_returns_top_k_with_reasons(lib):
    out = recommend(lib, pure(lib, "Steady but late"), 0.4)
    assert len(out) == 5
    assert all(c["reason"] for c in out)
    assert [c["score"] for c in out] == sorted((c["score"] for c in out), reverse=True)


def test_deterministic(lib):
    args = (lib, pure(lib, "Active but struggling"), 0.8, {"mean_days_late": 4},
            {"type": "TMA", "difficulty": "hard", "due_days": 2})
    assert recommend(*args) == recommend(*args)


def test_profiles_get_different_sheets(lib):
    a = {c["id"] for c in recommend(lib, pure(lib, "Engaged achievers"), 0.1)}
    b = {c["id"] for c in recommend(lib, pure(lib, "Low-engagement strugglers"), 0.1)}
    assert a != b


def test_high_risk_promotes_outreach(lib):
    u = pure(lib, "Middle of the pack")
    low = [c["id"] for c in recommend(lib, u, 0.1, top_k=27)]
    high = [c["id"] for c in recommend(lib, u, 0.95, top_k=27)]
    assert high.index("c11") < low.index("c11")


def test_deadline_promotes_reminder(lib):
    u = pure(lib, "Engaged achievers")
    far = recommend(lib, u, 0.2, assignment={"due_days": 14}, top_k=27)
    near = recommend(lib, u, 0.2, assignment={"due_days": 2}, top_k=27)
    rank = lambda out: [c["id"] for c in out].index("c04")  # noqa: E731
    assert rank(near) < rank(far)


def test_skill_group_title_and_bonus(lib):
    sg = {"name": "Fractions", "accuracy": 0.5, "overall_accuracy": 0.75}
    out = recommend(lib, pure(lib, "Active but struggling"), 0.3, skill_group=sg)
    titles = " ".join(c["title"] for c in out)
    assert "Fractions" in titles


def test_fuzzy_blend_mixes_two_profiles(lib):
    a = {c["id"] for c in recommend(lib, pure(lib, "Engaged achievers"), 0.1)}
    b = {c["id"] for c in recommend(lib, pure(lib, "Steady but late"), 0.1)}
    mix = {p: 0.0 for p in lib.profiles} | {"Engaged achievers": 0.5, "Steady but late": 0.5}
    m = {c["id"] for c in recommend(lib, mix, 0.1)}
    assert m & a and m & b
