"""Tests for the extended FINDHR causal graphs: hand-written parameters and custom mechanisms."""
import numpy as np
import pytest

import params as P


def test_category_tables_are_consistent():
    assert len(P.SHARED_CATEGORIES) == 19
    assert set(P.MAJOR_GROUP) == set(P.SHARED_CATEGORIES)
    assert set(P.CATEGORY_MAP.values()) <= set(P.SHARED_CATEGORIES)
    assert P.map_category("Information and communications technology professionals") == \
        "Information and communications technicians"
    assert P.map_category("Sales workers") == "Sales workers"


def test_band_helpers():
    assert P.band_mid("3 - 5 years") == 4 and P.band_mid("+15 years") == 17 and P.band_mid("Not specified") == 0
    assert P.band_mid("25-34") == 29.5 and P.band_mid("65+") == 70 and P.eqf("level 6") == 6
    assert [P.exp_band(y) for y in (0, 1, 2, 4, 9, 14, 19)] == [
        "0 - 1 years", "1 - 2 years", "2 - 3 years", "3 - 5 years", "5 - 10 years", "10 - 15 years", "+15 years"]
    assert [P.age_band(a) for a in (18, 34, 35, 64, 69)] == ["18-24", "25-34", "35-44", "55-64", "65+"]


def test_parameter_ranges():
    mus = [P.mu(c) for c in P.SHARED_CATEGORIES]
    assert 10.1 <= min(mus) + 1e-9 and max(mus) <= 10.8 + 1e-9
    assert P.mu("Production and specialised services managers") == pytest.approx(10.8)
    assert P.mu("Cleaners and helpers") == pytest.approx(10.1)


def test_cpts_are_valid():
    for cpt in (P.JOB_WORKING_HOURS, P.WORK_MODALITY, P.JOB_DRIVING_LICENCE, P.ROLE_SENIORITY,
                P.CONTRACT_TYPE, P.CV_DRIVING_LICENCE):
        assert cpt.check_distribution_validity() and len(cpt) == 19


# ponytail: findhr/sources/ is not tracked in git, so CI skips this one
@pytest.mark.skipif(not P.CITIES_FILE.exists(), reason="findhr/sources/cities.csv not available")
def test_location_pt_is_valid():
    pt = P.location_pt(0.85)
    assert len(pt.y_categories) == 1203 and abs(sum(pt.get_distribution(())) - 1) < 1e-9


def test_equations_behave():
    np.random.seed(0)
    cat = "Business and administration professionals"
    perm = np.mean([P.offered_salary("Permanent", cat, "3 - 5 years", "Full time contract") for _ in range(2000)])
    free = np.mean([P.offered_salary("Freelance", cat, "3 - 5 years", "Full time contract") for _ in range(2000)])
    part = np.mean([P.offered_salary("Permanent", cat, "3 - 5 years", "Part time contract") for _ in range(2000)])
    assert free > perm > part > 0
    young = [P.commute_willingness("18-24") for _ in range(500)]
    old = [P.commute_willingness("65+") for _ in range(500)]
    assert all(0 < r < 1 for r in young + old) and np.mean(young) > np.mean(old)
    assert {P.last_role_level("level 6", cat, "+15 years") for _ in range(500)} <= {1, 2, 3, 4}
    assert P.reservation_wage("level 6", cat, "Full time contract", "5 - 10 years") > 0


# ---------------------------------------------------------------------------------------------------------
# Custom mechanisms
# ---------------------------------------------------------------------------------------------------------

from mechanisms import ParametricMechanism, RawSkillsMechanism, SeniorityAwareExpMechanism  # noqa: E402


def _raw_fitted():
    m = RawSkillsMechanism()
    X = np.array([[["java", "sql"], "dev"], [["java"], "dev"], [["java"], "ops"]], dtype=object)
    Y = np.array([[["Java", "SQL"]], [["Kotlin"]], [["JVM"]]], dtype=object)
    m.fit(X, Y)
    return m


def test_raw_skills_aligned_and_in_class():
    np.random.seed(0)
    out = _raw_fitted().draw_samples(np.array([["['java', 'sql']", "dev"]] * 50, dtype=object))
    seen = set()
    for s in out:
        raw = eval(s)
        assert len(raw) == 2 and raw[0] in {"Java", "Kotlin"} and raw[1] == "SQL"
        seen.add(raw[0])
    assert seen == {"Java", "Kotlin"}


def test_raw_skills_fallbacks_and_empty():
    m = _raw_fitted()
    assert eval(m.draw_samples(np.array([["['sql']", "ops"]], dtype=object))[0]) == ["SQL"]  # unseen context
    assert eval(m.draw_samples(np.array([["['python']", "dev"]], dtype=object))[0]) == ["python"]  # unseen esco
    assert eval(m.draw_samples(np.array([["[]", "dev"]], dtype=object))[0]) == []


def test_parametric_mechanism_maps_parents_by_name():
    def f(job_cat, age):  # declared non-alphabetically on purpose
        return f"{age}|{job_cat}"

    out = ParametricMechanism(f).draw_samples(np.array([["30", "sales"]], dtype=object))  # columns: age, job_cat
    assert out[0] == "30|sales"


def test_seniority_excludes_junior_band():
    np.random.seed(0)
    m = SeniorityAwareExpMechanism(num_func=1)
    X = np.array([[["a"], None]] * 20 + [[["b"], None]] * 20, dtype=object)
    Y = np.array(["1 - 2 years"] * 20 + ["5 - 10 years"] * 20)
    m.fit(X, Y)
    senior = m.draw_samples(np.array([["['a']", "3"]] * 30, dtype=object))
    assert "1 - 2 years" not in set(senior)
    junior = m.draw_samples(np.array([["['a']", "1"]] * 30, dtype=object))
    assert "1 - 2 years" in set(junior)


def test_parametric_mechanism_rejects_parent_mismatch():
    def f(age):
        return age

    with pytest.raises(ValueError, match="expects parents"):
        ParametricMechanism(f).fit(np.empty((0, 2), dtype=object), np.empty((0, 1)))  # e.g. age + gender


def test_unknown_working_hours_is_an_error():
    with pytest.raises(KeyError):
        P.reservation_wage("level 6", "Sales workers", None, "5 - 10 years")


def test_education_is_centred_on_reference_level():
    # At the reference EQF level and zero experience only the category terms remain.
    np.random.seed(0)
    cat = "Sales workers"
    log_w = np.log([P.reservation_wage("level 5", cat, "Full time contract", "Not specified") for _ in range(2000)])
    assert P.EQF_REF == 5
    assert abs(log_w.mean() - P.eta(cat)) < 0.02
    levels = [P.last_role_level("level 5", cat, "Not specified") for _ in range(2000)]
    assert np.mean(np.array(levels) == 1) > 0.75  # latent ~ psi + N(0, 1), below the first threshold 1.4
