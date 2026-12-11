"""
Custom causal mechanisms needed by the extended FINDHR graphs and missing from causal_sdg.

dowhy passes a node's parents in alphabetical order (dowhy.graph.get_ordered_predecessors), so
parent columns are indexed accordingly.
"""
import inspect
from collections import Counter, defaultdict
from typing import Callable, List, Tuple

import numpy as np
from dowhy.gcm.causal_mechanisms import ConditionalStochasticModel
from numpy import ndarray

from causal_sdg import List2NominalMechanism

_parse_list = List2NominalMechanism._parse_list_like


def _draw(counts: Counter) -> str:
    values = list(counts)
    weights = np.fromiter(counts.values(), dtype=float)
    return values[np.random.choice(len(values), p=weights / weights.sum())]


class RawSkillsMechanism(ConditionalStochasticModel):
    """
    Raw (surface) form of each ESCO skill, P(raw | esco, context), estimated from position-aligned lists.

    Parents: (esco_skills, context) where context is `occupation` (jobs) or `job_cat` (CVs); both sort after
    `esco_skills`, so column 0 is the ESCO list and column 1 the context. One raw form is drawn per ESCO skill,
    keeping the order. Unseen (esco, context): fall back to the counts of esco over all contexts, then to esco.
    """

    def __init__(self):
        self.counts = defaultdict(Counter)  # (esco, context) -> Counter(raw)
        self.counts_any = defaultdict(Counter)  # esco -> Counter(raw)

    def fit(self, X: ndarray, Y: ndarray) -> None:
        for (esco_list, context), raw_list in zip(X, Y.reshape(-1)):
            for esco, raw in zip(_parse_list(esco_list), _parse_list(raw_list)):
                self.counts[(esco, context)][raw] += 1
                self.counts_any[esco][raw] += 1

    def _raw_form(self, esco: str, context: str) -> str:
        if (esco, context) in self.counts:
            return _draw(self.counts[(esco, context)])
        if esco in self.counts_any:
            return _draw(self.counts_any[esco])
        return esco

    def draw_samples(self, parent_samples: ndarray) -> ndarray:
        return np.asarray([str([self._raw_form(esco, context) for esco in _parse_list(esco_list)])
                           for esco_list, context in parent_samples])

    def clone(self):
        return RawSkillsMechanism()


class ParametricMechanism(ConditionalStochasticModel):
    """
    Synthetic node defined by a structural equation `func`, whose argument names are the parent names
    (noise is drawn inside `func`). Nothing is fitted.
    """

    def __init__(self, func: Callable):
        self.func = func
        self.parents = sorted(inspect.signature(func).parameters)  # dowhy column order

    def fit(self, X: ndarray, Y: ndarray) -> None:
        # zip() would silently drop extra parents (e.g. a new bias edge the equation ignores)
        if X.shape[1] != len(self.parents):
            raise ValueError(f"{self.func.__name__} expects parents {self.parents}, got {X.shape[1]} columns")

    def draw_samples(self, parent_samples: ndarray) -> ndarray:
        return np.asarray([self.func(**dict(zip(self.parents, row))) for row in parent_samples])

    def clone(self):
        return ParametricMechanism(self.func)


class SeniorityAwareExpMechanism(List2NominalMechanism):
    """
    `min_years_exp` from the skill list (List2NominalMechanism on column 0), constrained by `role_seniority`
    (column 1, synthetic hence not used for fitting): senior roles (>= 3) never ask for "1 - 2 years".
    """

    JUNIOR_BAND, FALLBACK_BAND = "1 - 2 years", "2 - 3 years"

    def fit(self, X: ndarray, Y: ndarray) -> None:
        super().fit(X[:, :1], Y)
        self.dim_input = 2

    def strategy(self, X: Tuple, elements: int) -> List:
        encoded = self.X_list_encoder.transform([_parse_list(X[0])])
        probs = self.cls.estimate_probabilities(encoded)[0].astype(float)
        names = self.cls.get_class_names(np.arange(len(probs)))
        if int(X[1]) >= 3:
            probs[[name == self.JUNIOR_BAND for name in names]] = 0
        if probs.sum() == 0:
            return self.FALLBACK_BAND
        return names[np.random.choice(len(names), p=probs / probs.sum())]

    def clone(self):
        return SeniorityAwareExpMechanism(num_func=self.num_skill_distribution)
