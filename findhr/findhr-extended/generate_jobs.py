"""
Causal generator of synthetic job offers (graph G_J of the extended FINDHR model, neutral baseline).

Nodes found in the raw data (occupation, job_category, esco_skills, raw_skills, min_edu_eqf, min_years_exp)
are learned from it; the others are synthetic, with parameters in params.py.
See docs/superpowers/specs/2026-12-11-findhr-extended-causal-graphs-design.md.

Run: python findhr/findhr-extended/generate_jobs.py  ->  findhr/findhr-extended/dts/jobs.json
"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from dowhy import gcm

import params as P
from causal_sdg import (CausalGenerator, ConditionalMechanismFromDict, FunctionApplying, List2NominalMechanism,
                        Str2ListProcessing, StochasticMechanismFromDict, make_dist_from_dataframe2)
from mechanisms import ParametricMechanism, RawSkillsMechanism, SeniorityAwareExpMechanism

HERE = Path(__file__).resolve().parent
N_JOBS = 1000

EDGES = [
    ("occupation", "job_category"), ("occupation", "esco_skills"), ("occupation", "raw_skills"),
    ("esco_skills", "raw_skills"), ("esco_skills", "min_edu_eqf"), ("esco_skills", "min_years_exp"),
    ("role_seniority", "min_years_exp"), ("min_years_exp", "age_constraint"),
    ("job_category", "working_hours"), ("job_category", "work_modality"), ("job_category", "driving_licence"),
    ("job_category", "role_seniority"), ("job_category", "contract_type"),
    ("contract_type", "offered_salary"), ("job_category", "offered_salary"),
    ("min_years_exp", "offered_salary"), ("working_hours", "offered_salary"),
]
SYNTHETIC = ["job_location", "add_plus", "working_hours", "work_modality", "driving_licence", "role_seniority",
             "age_constraint", "contract_type", "offered_salary"]


def split_skills(pairs: list) -> tuple[list, list]:
    """[[raw, esco | None], ...] -> position-aligned (esco list, raw list), dropping pairs without ESCO."""
    kept = [(raw, esco) for raw, esco in pairs if esco is not None]
    return [esco for _, esco in kept], [raw for raw, _ in kept]


def load_jobs() -> pd.DataFrame:
    job_dt = pd.DataFrame(json.loads((HERE / "raw" / "raw_job_offer_dt.json").read_text(encoding="utf-8")))
    job_dt["esco_skills"], job_dt["raw_skills"] = zip(*job_dt["skills"].map(split_skills))
    job_dt["job_category"] = job_dt["job_category"].map(P.map_category)
    job_dt = job_dt.rename(columns={"years_experience": "min_years_exp", "edu_eqf": "min_edu_eqf"})
    for node in SYNTHETIC:
        job_dt[node] = None
    return job_dt[["occupation", "job_category", "esco_skills", "raw_skills", "min_edu_eqf", "min_years_exp"]
                  + SYNTHETIC]


def build_generator(job_dt: pd.DataFrame) -> CausalGenerator:
    mechanisms = {
        "occupation": gcm.EmpiricalDistribution(),
        "job_category": ConditionalMechanismFromDict(
            make_dist_from_dataframe2(data=job_dt, X="occupation", Y="job_category"), num_func=1),
        "job_location": StochasticMechanismFromDict(P.location_pt(1.0), num_func=1),
        "add_plus": StochasticMechanismFromDict(P.JOB_ADD_PLUS, num_func=1),
        "working_hours": ConditionalMechanismFromDict(P.JOB_WORKING_HOURS, num_func=1),
        "work_modality": ConditionalMechanismFromDict(P.WORK_MODALITY, num_func=1),
        "driving_licence": ConditionalMechanismFromDict(P.JOB_DRIVING_LICENCE, num_func=1),
        "role_seniority": ConditionalMechanismFromDict(P.ROLE_SENIORITY, num_func=1),
        "esco_skills": ConditionalMechanismFromDict(
            make_dist_from_dataframe2(data=job_dt, X="occupation", Y="esco_skills", marginal_on="occupation"),
            num_func=lambda: np.random.randint(2, 5), return_always_list=True),  # k_J in {2, 3, 4}
        "raw_skills": RawSkillsMechanism(),
        "min_edu_eqf": List2NominalMechanism(num_func=1),
        "min_years_exp": SeniorityAwareExpMechanism(num_func=1),
        "age_constraint": ConditionalMechanismFromDict(P.AGE_CONSTRAINT, num_func=1),
        "contract_type": ConditionalMechanismFromDict(P.CONTRACT_TYPE, num_func=1),
        "offered_salary": ParametricMechanism(P.offered_salary),
    }
    post_processing = FunctionApplying({
        "esco_list": Str2ListProcessing(feature_name="esco_list", apply_on=["esco_skills"], replace=True),
        "raw_list": Str2ListProcessing(feature_name="raw_list", apply_on=["raw_skills"], replace=True),
    })
    graph = nx.DiGraph()
    graph.add_nodes_from(mechanisms)
    graph.add_edges_from(EDGES)

    sdg = CausalGenerator(direct_graph=graph, post_processing=post_processing)
    sdg.custom_fit(dataset=job_dt, causal_mechanisms=mechanisms)
    return sdg


def check_jobs(sdt: pd.DataFrame, job_dt: pd.DataFrame) -> None:
    seen = {(raw, esco, occ) for occ, escos, raws in job_dt[["occupation", "esco_skills", "raw_skills"]].values
            for esco, raw in zip(escos, raws)}
    for occ, escos, raws in sdt[["occupation", "esco_skills", "raw_skills"]].values:
        assert len(escos) == len(raws), (escos, raws)
        assert all((raw, esco, occ) in seen for esco, raw in zip(escos, raws)), (occ, escos, raws)
    senior = sdt["role_seniority"].astype(int) >= 3
    assert (sdt.loc[senior, "min_years_exp"] != "1 - 2 years").all()
    assert (sdt["offered_salary"].astype(float) > 0).all()
    assert set(sdt["job_location"]) <= set(P.location_pt(1.0).y_categories)
    assert set(sdt["job_category"]) <= set(P.SHARED_CATEGORIES)


if __name__ == "__main__":
    job_dt = load_jobs()
    sdg = build_generator(job_dt)
    sdt = sdg.sample(elements=N_JOBS, fill_missing="uniform")
    check_jobs(sdt, job_dt)
    sdt.index.rename("jobPostId", inplace=True)
    sdt = sdt.reset_index()
    sdg.save(sdt=sdt, folder=HERE / "dts", name="jobs.json", add_file_info=False)
    print(sdt.drop(columns=["esco_skills", "raw_skills"]).describe(include="all").T)
