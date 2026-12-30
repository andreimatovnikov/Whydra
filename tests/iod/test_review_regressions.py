"""Regression cases from the review of PR #12."""

import json
import os
import subprocess
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from whydra.algorithms.iod import StandaloneIOD
from whydra.algorithms.iod._iod import IOD, fisher_z_test
from whydra.algorithms.iod._iod_reference import MAGView, stage1_violations
from whydra.algorithms.iod._iod_search import pag_key

from .fixtures import demo_frames, split_frames


def test_selection_mag_completion():
    edges = [tuple(edge) for edge in ("AB", "BC", "CD", "DA", "AE", "AF", "EF")]
    truth = nx.Graph(edges)

    def oracle(_df, x, y, z):
        # For an undirected MAG, ordinary graph separation is m-separation.
        return float(not nx.has_path(truth.subgraph(set(truth) - set(z)), x, y))

    frames = [
        pd.DataFrame(np.zeros((1, len(scope))), columns=pd.Index(list(scope)))
        for scope in ("ABCDE", "ABCDF")
    ]
    outputs = []
    for paper in (True, False):
        model = IOD(
            local_test=oracle,
            stage2_mode="sequential" if paper else "stable",
            prune=not paper,
            constraint_prune=not paper,
            literal_tail=paper,
        ).fit(frames)
        assert model.diagnostics_["complete"]
        assert len(model.pags_) == 4
        assert any(
            {tuple(sorted(edge)) for edge in pag.edges()}
            == {tuple(sorted(edge)) for edge in truth.edges()}
            for pag in model.pags_
        )
        assert all(MAGView(rep).is_mag() for rep in model.representatives_)
        assert all(
            not any(stage1_violations(rep, model.stage1_).values())
            for rep in model.representatives_
        )
        if paper:
            assert model.diagnostics_["alternative_completions"] >= 1
        outputs.append({pag_key(pag) for pag in model.pags_})
    assert outputs[0] == outputs[1]


def test_hash_seed_reproducibility():
    code = """
import json
import pandas as pd
from tests.iod.test_independent_4nodes import IndependentCI, QUERY_INDEX
from whydra.algorithms.iod._iod import MultiDataset, MixedGraph, iod_stage1
from whydra.algorithms.iod._iod_algorithm3 import iod_algorithm3
from whydra.algorithms.iod._iod_search import pag_key
scopes = ('ABC', 'BCD', 'AD')
data = MultiDataset([pd.DataFrame([[0] * len(s)], columns=list(s)) for s in scopes])
ci = IndependentCI(data, 1 << QUERY_INDEX[0, 3, 0])
stage = iod_stage1(data, ci, mode='sequential')
r = iod_algorithm3(stage, MixedGraph, max_states=1042, timeout_seconds=30,
                   prune=False, constraint_prune=False, literal_tail=True)
print(json.dumps([r['complete'], r['states'], [pag_key(g) for g in r['pags']]]))
"""
    root = Path(__file__).resolve().parents[2]
    results = [
        json.loads(
            subprocess.check_output(
                [sys.executable, "-c", code],
                cwd=root,
                env={**os.environ, "PYTHONHASHSEED": seed},
                text=True,
                timeout=60,
            )
        )
        for seed in ("1", "6", "42")
    ]
    assert results[0] == results[1] == results[2]
    complete, states, candidates = results[0]
    assert complete
    assert states <= 1042
    assert len(candidates) == 6


@pytest.mark.parametrize("backend", ["native", "whydra"])
def test_fisher_backend_singular_and_scaled(backend):
    model = StandaloneIOD(ci_backend=backend)
    identical = pd.DataFrame({"A": range(10), "B": range(10)})
    with pytest.raises(ValueError, match=r"singular|ill-conditioned"):
        model.run([identical])
    frames = split_frames(demo_frames()[1], ["ABC", "BCD", "CDE"])
    model.run(frames)
    expected = {pag_key(g) for g in model.pags_}
    model.run([df * 1e-14 for df in frames])
    assert len(expected) == 28
    assert {pag_key(g) for g in model.pags_} == expected


def test_native_fisher_scale_and_singularity():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(100, 3)), columns=pd.Index(list("ABC")))
    for z in ((), ("C",)):
        p = fisher_z_test(frame, "A", "B", z)
        assert fisher_z_test(frame * 1e-14, "A", "B", z) == pytest.approx(p)
        with pytest.raises(ValueError, match=r"singular|ill-conditioned"):
            fisher_z_test(frame.assign(B=frame.A), "A", "B", z)


def test_native_core_scaled_demo():
    frames = split_frames(demo_frames()[1], ["ABC", "BCD", "CDE"])
    opts = {
        "stage2_mode": "sequential",
        "prune": False,
        "constraint_prune": False,
        "literal_tail": True,
    }
    model = IOD(**opts).fit(frames)
    expected = {pag_key(g) for g in model.pags_}
    model.fit([df * 1e-14 for df in frames])
    assert len(expected) == 28
    assert {pag_key(g) for g in model.pags_} == expected


@pytest.mark.parametrize("backend", ["native", "whydra"])
@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"A": [np.nan]}),
        pd.DataFrame({"A": [np.inf]}),
        pd.DataFrame({"A": ["not numeric"]}),
        pd.DataFrame({"A": [1j]}),
        pd.DataFrame({"": [1.0]}),
    ],
)
def test_invalid_data_before_search(backend, frame):
    model = StandaloneIOD(ci_backend=backend)
    with pytest.raises(ValueError, match=r"finite real numeric|unique nonempty string"):
        model.run([frame])
    assert model.status_ == "error"
    assert not model.graphs_
    assert not model.pags_
    assert not model.partial_graphs_
    assert model.diagnostics_["ci_calls"] == 0
    assert model.diagnostics_["failed_phase"] == "input"
