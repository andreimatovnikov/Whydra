"""RAI-stable must return an acyclic CPDAG.

Whydra 0.2.0 rebuilt the final CPDAG from the working graph's parents and
oriented it without a cycle check. From about 30 variables on, most runs
returned a directed cycle, and the wrapper rejected the result with
``produced an invalid cpdag``. Each scmgen case below failed that way.
"""

import importlib.util
from itertools import combinations

import numpy as np
import pytest

from whydra import StandaloneRAIStable
from whydra.algorithms.standalone.rai_algo import _PDAG, DIRECTED, RAIStableLearner
from whydra.background_knowledge import find_directed_cycle
from whydra.scmgen import GraphConfig, MechanismConfig, ScenarioConfig, sample_scm

# (structure, variables, mean degree, seed); every case failed on 0.2.0.
SCMGEN_CASES = [
    ("er", 30, 3, 0),
    ("scale_free", 50, 3, 0),
    ("er", 50, 5, 1),
    ("er", 100, 3, 0),
    ("scale_free", 100, 5, 0),
]
CASE_IDS = [f"{s}-p{p}-k{k}-seed{seed}" for s, p, k, seed in SCMGEN_CASES]
RAI_IS_EXPERIMENTAL = pytest.mark.filterwarnings(
    "ignore:RAI is experimental:RuntimeWarning"
)


def _scmgen_data(structure, n_vars, degree, seed, n_samples=5000):
    """Sample linear-Gaussian data from an scmgen graph of upstream covariates."""
    graph = GraphConfig(
        n_confounders=0,
        n_modifiers=0,
        n_predictors=0,
        n_noise=0,
        n_instruments=0,
        n_upstream=n_vars,
        xx_density=degree / (n_vars - 1),
        xx_structure=structure,
    )
    scenario = ScenarioConfig(
        name="rai-acyclic-cpdag",
        graph=graph,
        mechanism=MechanismConfig(kind="linear"),
    )
    scm = sample_scm(scenario, seed, n_calib=2_000)
    columns = [f"x{i}" for i in range(n_vars)]
    return scm.sample(n_samples, seed).x[columns].to_numpy(dtype=np.float64)


def _cuda_available():
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return torch.cuda.is_available()


def _one_way_cycle(pdag):
    """Return a directed cycle among the one-way edges of a PDAG, or None."""
    nodes = sorted(pdag.nodes_set)
    matrix = np.zeros((len(nodes), len(nodes)), dtype=int)
    for child in nodes:
        for parent in pdag.parents(child):
            if child not in pdag.parents(parent):
                matrix[parent, child] = 1
                matrix[child, parent] = -1
    return find_directed_cycle(matrix, -1, 1)


def _pdag(n_nodes, directed=(), undirected=(), prevent_cycles=False):
    """Build a PDAG from (parent, child) and (node, node) pairs."""
    pdag = _PDAG(set(range(n_nodes)), prevent_cycles=prevent_cycles)
    for parent, child in directed:
        pdag.add_edges({parent}, child, arrowhead_type=DIRECTED)
    for node_i, node_j in undirected:
        pdag.add_edges({node_i}, node_j)
    return pdag


@RAI_IS_EXPERIMENTAL
@pytest.mark.parametrize(
    ("structure", "n_vars", "degree", "seed"), SCMGEN_CASES, ids=CASE_IDS
)
def test_rai_returns_acyclic_cpdag_on_scmgen_graphs(structure, n_vars, degree, seed):
    data = _scmgen_data(structure, n_vars, degree, seed)

    graph = StandaloneRAIStable(alpha=0.01, n_jobs=1).run(data)

    assert graph.graph_kind == "cpdag"
    assert find_directed_cycle(np.asarray(graph.graph), -1, 1) is None


@pytest.mark.cuda
@pytest.mark.skipif(not _cuda_available(), reason="CUDA required")
@RAI_IS_EXPERIMENTAL
@pytest.mark.parametrize(
    ("structure", "n_vars", "degree", "seed"), SCMGEN_CASES, ids=CASE_IDS
)
def test_rai_cuda_matches_cpu_on_scmgen_graphs(structure, n_vars, degree, seed):
    data = _scmgen_data(structure, n_vars, degree, seed)

    cpu = StandaloneRAIStable(alpha=0.01, n_jobs=1).run(data)
    cuda = StandaloneRAIStable(alpha=0.01, device="cuda").run(data)

    np.testing.assert_array_equal(np.asarray(cuda.graph), np.asarray(cpu.graph))
    assert find_directed_cycle(np.asarray(cuda.graph), -1, 1) is None


@pytest.mark.parametrize("prevent_cycles", [False, True])
def test_orientation_rules_skip_a_cycle_only_when_asked(prevent_cycles):
    # 0 -> 1 --- 2 -> 3 -> 1: R1 orients 1 -> 2, which closes 1 -> 2 -> 3 -> 1.
    pdag = _pdag(
        4,
        directed=[(0, 1), (2, 3), (3, 1)],
        undirected=[(1, 2)],
        prevent_cycles=prevent_cycles,
    )

    pdag.maximally_orient_pattern((1, 2, 3))

    if prevent_cycles:
        assert _one_way_cycle(pdag) is None
        assert pdag.parents(1) == {0, 2, 3}  # R2 orients 2 -> 1 instead.
    else:
        assert _one_way_cycle(pdag) is not None  # The reference behaviour.


def test_final_reorientation_skips_a_collider_that_closes_a_cycle():
    # A cyclic working graph 0 -> 1 -> 2 -> 0 in which every node of the
    # cycle has a second parent: 3 -> 0, 4 -> 1, 5 -> 2. Its three
    # colliders close the cycle again in the final CPDAG unless one is skipped.
    directed = [(0, 1), (1, 2), (2, 0), (3, 0), (4, 1), (5, 2)]
    rng = np.random.default_rng(0)
    learner = RAIStableLearner(
        data=rng.normal(size=(50, 6)),
        alpha=0.05,
        indep_test="fisherz",
        node_names=[f"X{i}" for i in range(6)],
    )
    learner.graph = _pdag(6, directed=directed)
    skeleton = {frozenset(edge) for edge in directed}

    learner._re_orient_skeleton()

    final = learner.graph
    assert final.prevent_cycles
    assert _one_way_cycle(final) is None
    assert {
        frozenset((i, j))
        for i, j in combinations(range(6), 2)
        if final.is_connected(i, j)
    } == skeleton
    assert (
        find_directed_cycle(np.asarray(learner._to_general_graph().graph), -1, 1)
        is None
    )
