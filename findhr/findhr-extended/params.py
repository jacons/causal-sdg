"""
Hand-written parameters of the extended FINDHR causal graphs (job offers G_J and CVs G_C).

Every number that does not come from the training data lives here: the category map, the per-category
parameters, the CPTs of synthetic categorical nodes and the structural equations of synthetic numeric
nodes (see docs/superpowers/specs/2026-12-11-findhr-extended-causal-graphs-design.md).
This is the single place to edit when injecting bias into the neutral baseline.

The structural equations take their parents as keyword arguments named after the parent nodes:
they are wrapped by mechanisms.ParametricMechanism. Parent values coming from CPT nodes arrive as strings.
"""
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from causal_sdg import CPTData, PTData

CITIES_FILE = Path(__file__).resolve().parent.parent / "sources" / "cities.csv"

# ---------------------------------------------------------------------------------------------------------
# Categories
# ---------------------------------------------------------------------------------------------------------

# ISCO level-2 categories present in both the job and the CV data, with their ISCO major group
# (1 managers, 2 professionals, 3 technicians, 4 clerks, 5 service/sales, 7 craft, 9 elementary).
MAJOR_GROUP = {
    "Production and specialised services managers": 1,
    "Hospitality, retail and other services managers": 1,
    "Science and engineering professionals": 2,
    "Health professionals": 2,
    "Teaching professionals": 2,
    "Business and administration professionals": 2,
    "Legal, social and cultural professionals": 2,
    "Information and communications technicians": 3,
    "General and keyboard clerks": 4,
    "Personal service workers": 5,
    "Sales workers": 5,
    "Personal care workers": 5,
    "Protective services workers": 5,
    "Handicraft and printing workers": 7,
    "Food processing, wood working, garment and other craft and related trades workers": 7,
    "Cleaners and helpers": 9,
    "Agricultural, forestry and fishery labourers": 9,
    "Labourers in mining, construction, manufacturing and transport": 9,
    "Food preparation assistants": 9,
}
SHARED_CATEGORIES = list(MAJOR_GROUP)

_CRAFT = "Food processing, wood working, garment and other craft and related trades workers"
_LABOURERS = "Labourers in mining, construction, manufacturing and transport"
_MANAGERS = "Production and specialised services managers"
_CLERKS = "General and keyboard clerks"
_AGRICULTURE = "Agricultural, forestry and fishery labourers"

# Categories outside the shared ones -> closest shared category (hand-made approximation).
CATEGORY_MAP = {
    "Information and communications technology professionals": "Information and communications technicians",
    "Business and administration associate professionals": "Business and administration professionals",
    "Administrative and commercial managers": _MANAGERS,
    "Chief executives, senior officials and legislators": _MANAGERS,
    "Science and engineering associate professionals": "Science and engineering professionals",
    "Health associate professionals": "Health professionals",
    "Legal, social, cultural and related associate professionals": "Legal, social and cultural professionals",
    "Numerical and material recording clerks": _CLERKS,
    "Customer services clerks": _CLERKS,
    "Other clerical support workers": _CLERKS,
    "Metal, machinery and related trades workers": _CRAFT,
    "Electrical and electronic trades workers": _CRAFT,
    "Building and related trades workers, excluding electricians": _CRAFT,
    "Drivers and mobile plant operators": _LABOURERS,
    "Stationary plant and machine operators": _LABOURERS,
    "Assemblers": _LABOURERS,
    "Street and related sales and service workers": "Sales workers",
    "Market-oriented skilled agricultural workers": _AGRICULTURE,
    "Market-oriented skilled forestry, fishery and hunting workers": _AGRICULTURE,
    "Refuse workers and other elementary workers": "Cleaners and helpers",
    "Commissioned armed forces officers": "Protective services workers",  # CV only
}

# Consulting / project-based roles (md: different contract mix).
PROJECT_CATEGORIES = {
    "Information and communications technicians",
    "Science and engineering professionals",
    "Legal, social and cultural professionals",
}


def map_category(cat: str) -> str:
    return CATEGORY_MAP.get(cat, cat)


def group(cat: str) -> str:
    """'office' for ISCO major groups 1-4, 'on-site' otherwise (md: ICT/administration vs operational roles)."""
    return "office" if MAJOR_GROUP[cat] <= 4 else "on-site"


def _linear_in_group(cat: str, top: float, bottom: float) -> float:
    # ponytail: linear in the ISCO major group, a coarse proxy of the category's pay level
    return top - (top - bottom) * (MAJOR_GROUP[cat] - 1) / 8


def mu(cat: str) -> float:
    """Base log-salary offered (md range [10.1, 10.8])."""
    return _linear_in_group(cat, 10.8, 10.1)


def eta(cat: str) -> float:
    """Base log reservation wage (md range [10.0, 10.6])."""
    return _linear_in_group(cat, 10.6, 10.0)


def psi(cat: str) -> float:
    """Category shift of the latent role level (md range [-0.2, 0.2])."""
    return _linear_in_group(cat, 0.2, -0.2)


# ---------------------------------------------------------------------------------------------------------
# Band helpers
# ---------------------------------------------------------------------------------------------------------

def band_mid(band: str) -> float:
    """Numeric centre of an experience band ('3 - 5 years', '+15 years', 'Not specified') or age band ('25-34', '65+')."""
    if band == "Not specified":
        return 0
    if band == "+15 years":
        return 17  # mean of the 15-19 values observed in the CV data
    if band == "65+":
        return 70
    low, high = band.replace(" years", "").replace(" ", "").split("-")
    return (int(low) + int(high)) / 2


def eqf(level: str) -> int:
    """'level 6' -> 6."""
    return int(level.split()[1])


def exp_band(years: int) -> str:
    for upper, band in ((0, "0 - 1 years"), (1, "1 - 2 years"), (2, "2 - 3 years"), (4, "3 - 5 years"),
                        (9, "5 - 10 years"), (14, "10 - 15 years")):
        if years <= upper:
            return band
    return "+15 years"


def age_band(age: int) -> str:
    for upper, band in ((24, "18-24"), (34, "25-34"), (44, "35-44"), (54, "45-54"), (64, "55-64")):
        if age <= upper:
            return band
    return "65+"


# ---------------------------------------------------------------------------------------------------------
# CPTs of synthetic categorical nodes
# ---------------------------------------------------------------------------------------------------------

def cpt_by_category(probs: Callable[[str], list[float]], y_categories: list) -> CPTData:
    """One CPT row per shared category."""
    return CPTData(cpt={(cat,): probs(cat) for cat in SHARED_CATEGORIES}, y_categories=y_categories)


def location_pt(exponent: float) -> PTData:
    """Cities weighted by population share ** exponent."""
    cities = pd.read_csv(CITIES_FILE)
    p = cities["dis_pop"].to_numpy() ** exponent
    return PTData(cpt={(): p / p.sum()}, y_categories=cities["comune"].tolist())


def _softmax(nu: list[float]) -> list[float]:
    e = np.exp(nu)
    return list(e / e.sum())


_NU = {"office": [0.2, 1.5, 1.2], "on-site": [3.5, 0.5, -2.0]}

# Job offer (G_J)
JOB_WORKING_HOURS = cpt_by_category(lambda c: [0.15, 0.85] if group(c) == "office" else [0.35, 0.65],
                                    ["Part time contract", "Full time contract"])
WORK_MODALITY = cpt_by_category(lambda c: _softmax(_NU[group(c)]), ["On-site", "Hybrid", "Full-Remote"])
JOB_DRIVING_LICENCE = cpt_by_category(lambda c: [0.3, 0.7] if group(c) == "office" else [0.6, 0.4], [1, 0])
ROLE_SENIORITY = cpt_by_category(lambda c: [0.25, 0.40, 0.25, 0.10], [1, 2, 3, 4])
CONTRACT_TYPE = cpt_by_category(
    lambda c: [0.30, 0.45, 0.25] if c in PROJECT_CATEGORIES else [0.75, 0.15, 0.10],
    ["Permanent", "Fixed-term", "Freelance"])
AGE_CONSTRAINT = CPTData(  # unchanged from old_ref/generate_job.py
    cpt={
        ("1 - 2 years",): [0.4, 0.6],
        ("2 - 3 years",): [0.3, 0.7],
        ("3 - 5 years",): [0.1, 0.9],
        ("5 - 10 years",): [0, 1],
        ("Not specified",): [0, 1],
    },
    y_categories=[0, 1])
JOB_ADD_PLUS = PTData(cpt={(): [0, 1]}, y_categories=[0, 1])

# CV (G_C)
CV_JOB_CAT = PTData(cpt={(): np.full(len(SHARED_CATEGORIES), 1 / len(SHARED_CATEGORIES))},
                    y_categories=SHARED_CATEGORIES)
CV_WORKING_HOURS = PTData(cpt={(): [0.30, 0.70]}, y_categories=["Part time contract", "Full time contract"])
CV_DRIVING_LICENCE = cpt_by_category(lambda c: [0.75, 0.25] if group(c) == "office" else [0.85, 0.15], [1, 0])
CV_ADD_PLUS = PTData(cpt={(): [0.33, 0.34, 0.33]}, y_categories=["No", "Half", "Yes"])

# ---------------------------------------------------------------------------------------------------------
# Structural equations of synthetic numeric nodes (argument names = parent node names)
# ---------------------------------------------------------------------------------------------------------

_CONTRACT_SHIFT = {"Permanent": 0.0, "Fixed-term": -0.05, "Freelance": 0.18}
# Education enters relative to this EQF level (the most common job requirement): with the absolute level,
# every candidate would ask 30-60% more than the category base wage and look overly senior.
EQF_REF = 5


def _log_hours(working_hours: str) -> float:
    return np.log({"Full time contract": 40, "Part time contract": 20}[working_hours] / 40)


def offered_salary(contract_type, job_category, min_years_exp, working_hours) -> float:
    log_s = (mu(job_category) + 0.045 * band_mid(min_years_exp) + 1.0 * _log_hours(working_hours)
             + _CONTRACT_SHIFT[contract_type] + np.random.normal(0, 0.12))
    return round(float(np.exp(log_s)))


def reservation_wage(edu_eqf, job_cat, working_hours, years_exp) -> float:
    log_w = (eta(job_cat) + 0.14 * np.sqrt(band_mid(years_exp)) + 0.08 * (eqf(edu_eqf) - EQF_REF)
             + 0.95 * _log_hours(working_hours) + np.random.normal(0, 0.10))
    return round(float(np.exp(log_w)))


def commute_willingness(age) -> float:
    z = 1.8 - 0.07 * (band_mid(age) - 20) + np.random.normal(0, 0.40)
    return float(1 / (1 + np.exp(-z)))


def last_role_level(edu_eqf, job_cat, years_exp) -> int:
    """Ordered probit: latent level cut at thresholds 1.4, 2.8, 4.5 -> {1, 2, 3, 4}."""
    latent = 0.22 * band_mid(years_exp) + 0.30 * (eqf(edu_eqf) - EQF_REF) + psi(job_cat) + np.random.normal(0, 1)
    return 1 + int(np.searchsorted([1.4, 2.8, 4.5], latent))
