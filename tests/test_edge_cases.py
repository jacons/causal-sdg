"""Regression tests for edge cases in CPTs, mechanisms and CausalGenerator."""
import networkx as nx
import numpy as np
import pandas as pd

from causal_sdg import (CausalGenerator, ConditionalMechanismFromDict, CPTData, FunctionApplying, PTData,
                        ReplacementProcessing, StochasticMechanismFromDict)


def _generator(fill_missing):
    """a -> b, where the CPT of b has no row for a='y'."""
    generator = CausalGenerator(nx.DiGraph([("a", "b")]))
    generator.custom_fit(pd.DataFrame(columns=["a", "b"]), {
        "a": StochasticMechanismFromDict(PTData({(): [0.0, 1.0]}, ["x", "y"])),
        "b": ConditionalMechanismFromDict(CPTData({("x",): [1.0, 0.0]}, ["u", "v"]), num_func=1,
                                          fill_missing=fill_missing),
    })
    return generator


def test_sample_keeps_mechanism_fill_missing_unless_overridden():
    generator = _generator("uniform")
    assert set(generator.sample(elements=50)["b"]) <= {"u", "v"}
    # an explicit argument applies to that call only
    assert set(generator.sample(elements=50, fill_missing="zero")["b"]) == {"[]"}
    assert set(generator.sample(elements=50)["b"]) <= {"u", "v"}


def test_integer_rows_with_marginalization():
    cpt = CPTData({("a", "x"): [1, 0], ("a", "y"): [0.5, 0.5]}, ["p", "q"], marginal_on=0)
    np.testing.assert_allclose(cpt.get_distribution(("a", "unseen")), [0.75, 0.25])


def test_all_zero_marginal_is_not_nan():
    cpt = CPTData({("a", "x"): [0.0, 0.0], ("b", "x"): [1.0, 0.0]}, ["p", "q"], marginal_on=0)
    np.testing.assert_allclose(cpt.get_distribution(("a", "unseen")), [0.0, 0.0])
    assert cpt.sample(("a", "unseen"), fill_missing="uniform")[0] in ("p", "q")


def test_validation_is_as_strict_as_sampling():
    assert not PTData({(): [0.33333] * 3}, ["a", "b", "c"]).is_valid
    assert not CPTData({("k",): [0.33333] * 3}, ["a", "b", "c"]).is_valid
    assert CPTData({("k",): [1 / 3] * 3}, ["a", "b", "c"]).is_valid


def test_numpy_integer_num_func():
    mechanism = StochasticMechanismFromDict(PTData({(): [0.5, 0.5]}, ["a", "b"]), num_func=np.int64(1))
    assert mechanism.get_num_elements() == 1


def test_apply_processing_on_empty_dataframe():
    generator = CausalGenerator(nx.DiGraph([("a", "b")]))
    processing = FunctionApplying({"r": ReplacementProcessing("_a", ["a"], True, "x", "z")})
    out = generator.apply_processing(pd.DataFrame(columns=["a", "b"]), processing)
    assert sorted(out.columns) == ["a", "b"]


def test_save_name_containing_a_dot(tmp_path):
    generator = CausalGenerator(nx.DiGraph([("a", "b")]))
    for name in ("run.v2", "run.v3.json"):
        generator.save(pd.DataFrame({"a": [1], "b": [2]}), tmp_path, name)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "run.v2.json", "run.v2_graph.txt", "run.v2_unique_values.json",
        "run.v3.json", "run.v3_graph.txt", "run.v3_unique_values.json",
    ]
