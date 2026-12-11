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
