import numpy as np
import pandas as pd
import pytest

from whydra.algorithms import StandaloneJPCMCIPlus


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_correlated_temporal_contexts_with_default_dataset_dummy(n_jobs):
    rng = np.random.default_rng(42)
    n = 150
    c1 = rng.normal(size=n)
    c2 = 0.9 * c1 + 0.3 * rng.normal(size=n)
    datasets = [
        pd.DataFrame({"Y": rng.normal(size=n), "C1": c1, "C2": c2}) for _ in range(3)
    ]

    model = StandaloneJPCMCIPlus(temporal_context=["C1", "C2"], n_jobs=n_jobs)
    graph = model.run(datasets)

    c1_index = model.node_names_.index("C1")
    c2_index = model.node_names_.index("C2")
    dummy_index = model.node_names_.index("__dataset_dummy__")
    assert graph.graph.shape == (3, 3)
    assert model.lag_graph_.shape == (4, 4, 2)
    assert model.node_roles_[dummy_index] == "space_dummy"
    assert not model.observed_context_parents_[c1_index]
    assert not model.observed_context_parents_[c2_index]
    assert model.lag_graph_[c1_index, c2_index, 0] == ""
    assert model.lag_graph_[c2_index, c1_index, 0] == ""


def test_observed_context_remains_a_lagged_parent_of_system_node():
    rng = np.random.default_rng(43)
    context = rng.normal(size=150)
    datasets = []
    for _ in range(3):
        system = rng.normal(size=context.size)
        system[1:] += 2.0 * context[:-1]
        datasets.append(pd.DataFrame({"Y": system, "C": context}))

    model = StandaloneJPCMCIPlus(temporal_context=["C"])
    model.run(datasets)

    context_index = model.node_names_.index("C")
    system_index = model.node_names_.index("Y")
    assert (context_index, -1) in model.observed_context_parents_[system_index]
    assert model.lag_graph_[context_index, system_index, 1] == "-->"
