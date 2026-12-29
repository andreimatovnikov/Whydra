"""Whydra integration status contract, using the previously exercised demo fixture."""

import numpy as np
import pandas as pd
import pytest

from whydra.algorithms.iod import StandaloneIOD

from .fixtures import demo_frames, split_frames


def test_contract():
    scopes = [["A", "B", "C"], ["B", "C", "D"], ["C", "D", "E"]]
    _, frames = demo_frames()
    inputs = split_frames(frames, scopes)
    _, ef = demo_frames(n=30, seeds=(5, 6, 7))
    empty_inputs = split_frames(ef, scopes)
    for name, parts, opts, expect in [
        ("ok", inputs, {}, "ok"),
        ("empty", empty_inputs, {}, "empty"),
        ("timeout", inputs, {"max_states": 1}, "timeout"),
        ("bad input", [], {}, "error"),
    ]:
        args = {
            "max_nodes": 8,
            "max_states": 2_000_000,
            "timeout_seconds": 15,
            "profile": "optimized",
            "check_consistency": True,
        }
        args.update(opts)
        model = StandaloneIOD(ci_backend="whydra", **args)
        error = None
        try:
            out = model.run(parts)
        except Exception as exc:
            error = exc
            out = []
        assert model.status_ == expect, (name, model.status_, error)
        assert bool(out) == (expect == "ok"), (name, len(out))
        if expect == "timeout":
            assert isinstance(error, TimeoutError)
        elif expect == "error":
            assert error is not None
        else:
            assert error is None
        print(name, model.status_, len(out), type(error).__name__ if error else None)


def test_partial_results_are_separate_and_reset():
    inputs = split_frames(demo_frames()[1], ["ABC", "BCD", "CDE"])
    originals = [df.copy(deep=True) for df in inputs]
    model = StandaloneIOD(profile="optimized", max_states=500)
    with pytest.raises(TimeoutError, match="budget"):
        model.run(inputs)
    assert model.status_ == "partial_pag"
    assert model.diagnostics_["adapter_status"] == "partial_pag"
    assert model.graphs_ == []
    partial = model.partial_graphs_
    assert 0 < len(partial) < 28
    assert all(g.graph_kind == "pag" for g in partial)
    for frame, original in zip(inputs, originals, strict=True):
        pd.testing.assert_frame_equal(frame, original)
    with pytest.raises(ValueError, match="No datasets"):
        model.run([])
    assert model.status_ == "error"
    assert model.partial_graphs_ == []


@pytest.mark.parametrize(
    ("opts", "error"),
    [
        ({"ci_backend": "bogus"}, ValueError),
        ({"n_jobs": 2}, NotImplementedError),
        *[
            ({name: value}, ValueError)
            for name in ("max_nodes", "max_states", "timeout_seconds")
            for value in (np.nan, np.inf, -np.inf, 0, -1, True)
        ],
        ({"max_nodes": 2.5}, ValueError),
        ({"max_states": 2.5}, ValueError),
    ],
)
def test_bad_options(opts, error):
    with pytest.raises(error):
        StandaloneIOD(**opts)


def test_input_preservation_and_repeatability():
    inputs = split_frames(demo_frames()[1], ["ABC", "BCD", "CDE"])
    originals = [df.copy(deep=True) for df in inputs]
    model = StandaloneIOD()
    first = model.run(inputs)
    second = model.run(inputs)
    assert len(first) == len(second) == 28
    for a, b in zip(first, second, strict=True):
        assert (a.graph == b.graph).all()
    for frame, original in zip(inputs, originals, strict=True):
        pd.testing.assert_frame_equal(frame, original)
