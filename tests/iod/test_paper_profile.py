"""Public profile and Algorithm 3 endpoint completion."""

import pytest

from whydra.algorithms.iod import StandaloneIOD
from whydra.algorithms.iod._iod import Endpoint, MixedGraph
from whydra.algorithms.iod._iod_algorithm3 import mag_representative
from whydra.algorithms.iod._iod_search import pag_key

from .fixtures import demo_frames, split_frames


def test_paper_profile():
    frames = split_frames(demo_frames()[1], ["ABC", "BCD", "CDE"])
    paper = StandaloneIOD(profile="paper_2011").fit(frames)
    default = StandaloneIOD().fit(frames)
    optimized = StandaloneIOD(profile="optimized").fit(frames)
    assert default.diagnostics_["profile"] == "paper_2011"
    assert {pag_key(g) for g in paper.pags_} == {pag_key(g) for g in optimized.pags_}
    assert paper.status_ == "ok"
    assert paper.diagnostics_["profile"] == "paper_2011"
    assert paper.diagnostics_["ci_combination"] == "fisher"
    assert paper.diagnostics_["stage2_mode"] == "sequential"
    assert not paper.diagnostics_["prune"]
    assert not paper.diagnostics_["constraint_prune"]
    assert paper.diagnostics_["skeletons"] == 256
    assert optimized.diagnostics_["stage2_mode"] == "stable"
    assert optimized.diagnostics_["prune"]
    assert len(paper.graphs_) == 28
    assert {pag_key(g) for g in paper.pags_} == {pag_key(g) for g in default.pags_}


def test_paper_budget():
    model = StandaloneIOD(profile="paper_2011", max_states=1)
    with pytest.raises(TimeoutError):
        model.fit(split_frames(demo_frames()[1], ["ABC", "BCD", "CDE"]))
    assert model.graphs_ == []
    assert model.diagnostics_["profile"] == "paper_2011"
    assert not model.diagnostics_["complete"]


@pytest.mark.parametrize(
    "options",
    [
        {"stage2_mode": "stable"},
        {"stage2_mode": "max_p"},
        {"ci_combination": "homogeneous_pool"},
        {"prune": True},
        {"constraint_prune": True},
        {"check_consistency": True},
        {"enforce_all_ci": True},
        {"use_remedges": False},
        {"indep_test": "chisq"},
    ],
)
def test_incompatible_options(options):
    with pytest.raises(ValueError, match=r"paper_2011 (requires|does not support)"):
        StandaloneIOD(profile="paper_2011", **options)


@pytest.mark.parametrize(("a", "b"), [("A", "B"), ("B", "A")])
def test_single_circle_line_18(a, b):
    graph = MixedGraph(["A", "B"])
    graph.add_edge(a, b, Endpoint.TAIL, Endpoint.CIRCLE)
    literal = mag_representative(graph, literal_tail=True)
    default = mag_representative(graph)
    assert literal is not None
    assert default is not None
    assert literal.endpoint(b, a) == Endpoint.TAIL
    assert default.endpoint(b, a) == Endpoint.ARROW
    assert graph.endpoint(b, a) == Endpoint.CIRCLE


@pytest.mark.parametrize(
    "options",
    [
        {"ci_combination": "homogeneous_pool"},
        {"stage2_mode": "max_p"},
        {"enforce_all_ci": True},
    ],
)
def test_optimized_rejects_removed_options(options):
    with pytest.raises(ValueError, match="optimized"):
        StandaloneIOD(profile="optimized", **options)
