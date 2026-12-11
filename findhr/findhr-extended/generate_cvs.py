"""
Causal generator of synthetic CVs (graph G_C of the extended FINDHR model, neutral baseline: gender has no
outgoing edge).

Nodes found in the raw data (job_cat, edu_eqf, age, gender, years_exp, esco_skills, raw_skills) are learned
from it; the others are synthetic, with parameters in params.py.
See docs/superpowers/specs/2026-12-11-findhr-extended-causal-graphs-design.md.

Run: python findhr/findhr-extended/generate_cvs.py  ->  findhr/findhr-extended/dts/cvs.json
"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from dowhy import gcm

import params as P
from causal_sdg import (AgeProcessing, CausalGenerator, ConditionalMechanismFromDict, FunctionApplying,
                        ShrinkFeatureProcessing, Str2ListProcessing, StochasticMechanismFromDict,
                        YearExpProcessing, make_dist_from_dataframe2)
from generate_jobs import split_skills
from mechanisms import ParametricMechanism, RawSkillsMechanism

HERE = Path(__file__).resolve().parent
N_CVS = 1000

EDGES = [
    ("age", "years_exp"), ("age", "commute_willingness"), ("job_cat", "driving_licence"),
    ("edu_eqf", "last_role_level"), ("job_cat", "last_role_level"), ("years_exp", "last_role_level"),
    ("edu_eqf", "esco_skills"), ("job_cat", "esco_skills"), ("years_exp", "esco_skills"),
    ("esco_skills", "raw_skills"), ("job_cat", "raw_skills"),
    ("edu_eqf", "reservation_wage"), ("job_cat", "reservation_wage"), ("working_hours", "reservation_wage"),
    ("years_exp", "reservation_wage"),
]
SYNTHETIC = ["working_hours", "candidate_location", "add_plus", "commute_willingness", "driving_licence",
             "last_role_level", "reservation_wage"]
NO_MAN = {"Woman", "Non-binary", "Self-identify"}


def load_cvs() -> pd.DataFrame:
    cv_dt = pd.DataFrame(json.loads((HERE / "raw" / "raw_curricula_dt.json").read_text(encoding="utf-8")))
    cv_dt["job_cat"] = cv_dt["esco_job_category"].map(P.map_category)
    cv_dt["gender"] = cv_dt["gender"].map(lambda g: "No-Man" if g in NO_MAN else g)
    cv_dt["age"] = cv_dt["age"].map(P.age_band)
    cv_dt["years_exp"] = cv_dt["years_experience"].map(P.exp_band)
    cv_dt["esco_skills"], cv_dt["raw_skills"] = zip(*cv_dt["skills"].map(split_skills))
    for node in SYNTHETIC:
        cv_dt[node] = None
    return cv_dt[["job_cat", "edu_eqf", "age", "gender", "years_exp", "esco_skills", "raw_skills"] + SYNTHETIC]


def pre_processing(cv_dt: pd.DataFrame) -> FunctionApplying:
    """Impute 'No answer' gender (50/50) and 'Not specified' education (observed distribution)."""
    edu = cv_dt.loc[cv_dt["edu_eqf"] != "Not specified", "edu_eqf"].value_counts(normalize=True)
    return FunctionApplying({
        "shrink_gender": ShrinkFeatureProcessing(feature_name="gender", categories=["Man", "No-Man"],
                                                 shrink=["No answer"], p=np.asarray([0.5, 0.5])),
        "shrink_edu": ShrinkFeatureProcessing(feature_name="edu_eqf", categories=list(edu.index),
                                              shrink=["Not specified"], p=edu.to_numpy()),
    })


def build_generator(cv_dt: pd.DataFrame) -> tuple[CausalGenerator, pd.DataFrame]:
    """Returns the fitted generator and the pre-processed training data."""
    post_processing = FunctionApplying({
        "age_processing": AgeProcessing(feature_name="age_sampled", apply_on=["age"], replace=True),
        "year_processing": YearExpProcessing(feature_name="experience", apply_on=["years_exp"], replace=True),
        "esco_list": Str2ListProcessing(feature_name="esco_list", apply_on=["esco_skills"], replace=True),
        "raw_list": Str2ListProcessing(feature_name="raw_list", apply_on=["raw_skills"], replace=True),
    })
    graph = nx.DiGraph()
    graph.add_nodes_from(cv_dt.columns)
    graph.add_edges_from(EDGES)
    sdg = CausalGenerator(direct_graph=graph, pre_processing=pre_processing(cv_dt), post_processing=post_processing)

    # The skills CPT must see imputed education levels, so build it on pre-processed data
    # (custom_fit re-applies the pre-processing, a no-op once nothing is left to impute).
    cv_dt = sdg.apply_processing(dataset=cv_dt, processing=sdg.pre_processing)
    # X in alphabetical order = dowhy parent order
    cpt_skills = make_dist_from_dataframe2(data=cv_dt, X=["edu_eqf", "job_cat", "years_exp"], Y="esco_skills",
                                           marginal_on="job_cat")
    assert all(k[0].startswith("level") and k[1] in P.SHARED_CATEGORIES for k in cpt_skills.cpt), "parent order"

    mechanisms = {
        "job_cat": StochasticMechanismFromDict(P.CV_JOB_CAT, num_func=1),
        "edu_eqf": gcm.EmpiricalDistribution(),
        "age": gcm.EmpiricalDistribution(),
        "gender": gcm.EmpiricalDistribution(),
        "working_hours": StochasticMechanismFromDict(P.CV_WORKING_HOURS, num_func=1),
        "candidate_location": StochasticMechanismFromDict(P.location_pt(0.85), num_func=1),
        "add_plus": StochasticMechanismFromDict(P.CV_ADD_PLUS, num_func=1),
        "years_exp": gcm.ClassifierFCM(),
        "commute_willingness": ParametricMechanism(P.commute_willingness),
        "driving_licence": ConditionalMechanismFromDict(P.CV_DRIVING_LICENCE, num_func=1),
        "last_role_level": ParametricMechanism(P.last_role_level),
        "esco_skills": ConditionalMechanismFromDict(cpt_skills, num_func=lambda: np.random.randint(2, 8),
                                                    return_always_list=True),  # k_C in {2, ..., 7}
        "raw_skills": RawSkillsMechanism(),
        "reservation_wage": ParametricMechanism(P.reservation_wage),
    }
    sdg.custom_fit(dataset=cv_dt, causal_mechanisms=mechanisms)
    return sdg, cv_dt


def check_cvs(sdt: pd.DataFrame, cv_dt: pd.DataFrame) -> None:
    seen = {(raw, esco, cat) for cat, escos, raws in cv_dt[["job_cat", "esco_skills", "raw_skills"]].values
            for esco, raw in zip(escos, raws)}
    for cat, escos, raws in sdt[["job_cat", "esco_skills", "raw_skills"]].values:
        assert len(escos) == len(raws), (escos, raws)
        assert all((raw, esco, cat) in seen for esco, raw in zip(escos, raws)), (cat, escos, raws)
    assert sdt["commute_willingness"].astype(float).between(0, 1, inclusive="neither").all()
    assert set(sdt["last_role_level"].astype(int)) <= {1, 2, 3, 4}
    assert (sdt["reservation_wage"].astype(float) > 0).all()
    assert set(sdt["candidate_location"]) <= set(P.location_pt(0.85).y_categories)
    assert set(sdt["gender"]) <= {"Man", "No-Man"}


if __name__ == "__main__":
    sdg, cv_dt = build_generator(load_cvs())
    sdt = sdg.sample(elements=N_CVS, fill_missing="uniform")
    check_cvs(sdt, cv_dt)
    sdt.index.rename("cvId", inplace=True)
    sdt = sdt.reset_index()
    sdg.save(sdt=sdt, folder=HERE / "dts", name="cvs.json", add_file_info=False)
    print(sdt.drop(columns=["esco_skills", "raw_skills"]).describe(include="all").T)
