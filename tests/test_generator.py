"""Regression tests for causal_sdg.generator.CausalGenerator."""
import networkx as nx
import numpy as np
import pandas as pd

from causal_sdg import (CausalGenerator, ConditionalMechanismFromDict, CPTData, FunctionApplying, PTData,
                        ReplacementProcessing, StochasticMechanismFromDict)


def test_replace_keeps_column_when_feature_name_equals_source():
    generator = CausalGenerator(nx.DiGraph([("a", "b")]))
    data = pd.DataFrame({"a": ["x", "k"], "b": ["y", "y"]})

    for feature_name in ("a", "_a"):
        replace = ReplacementProcessing(feature_name, ["a"], True, "x", "z")
        out = generator.apply_processing(data, FunctionApplying({"r": replace}))

        assert sorted(out.columns) == ["a", "b"]
        assert out["a"].tolist() == ["z", "k"]


def test_auto_fit_ignores_mechanisms_from_earlier_custom_fit():
    graph = nx.DiGraph([("a", "b")])
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"a": rng.choice(["x", "y"], 100), "b": rng.choice(["u", "v"], 100)})
    mechanisms = {
        "a": StochasticMechanismFromDict(PTData({(): [0.5, 0.5]}, ["x", "y"])),
        "b": ConditionalMechanismFromDict(CPTData({("x",): [1.0, 0.0], ("y",): [0.0, 1.0]}, ["u", "v"]), num_func=1),
    }
    first = CausalGenerator(graph)
    first.custom_fit(data, mechanisms)

    # a second generator on the same graph, and a refit of the first one
    for generator in (CausalGenerator(graph), first):
        generator.auto_fit(data)
        assert len(generator.sample(elements=10)) == 10


def test_generators_do_not_share_mechanisms():
    graph = nx.DiGraph([("a", "b")])
    CausalGenerator(graph).causal_model.set_causal_mechanism("a", StochasticMechanismFromDict(PTData({(): [1.0]}, ["x"])))

    assert "causal_mechanism" not in CausalGenerator(graph).causal_model.graph.nodes["a"]
    assert not graph.nodes["a"]
