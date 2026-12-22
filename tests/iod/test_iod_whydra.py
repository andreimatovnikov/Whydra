"""Offline conversion tests and explicit live Whydra integration tests."""

from itertools import product

import numpy as np

from whydra.algorithms.iod._iod import IOD, Endpoint, MixedGraph, fisher_z_test
from whydra.algorithms.iod._iod_whydra import (
    StandaloneIOD,
    WhydraLocalCI,
    evaluate_whydra,
    from_whydra_graph,
    from_whydra_matrix,
    to_whydra_graph,
    to_whydra_matrix,
)

from .fixtures import demo_frames, split_frames, true_pag


def test_offline():
    for a, b in product([1, 2, 3], repeat=2):
        g = MixedGraph(["B", "A", "C"])
        g.add_edge("A", "B", Endpoint(a), Endpoint(b))
        m = to_whydra_matrix(g, ["C", "B", "A"])
        assert m[2, 1] == [0, -1, 1, 2][b]
        assert m[1, 2] == [0, -1, 1, 2][a]
        assert np.array_equal(from_whydra_matrix(m, ["C", "B", "A"]).matrix, g.matrix)
    g = MixedGraph(["A", "B"])
    g.add_edge("A", "B", Endpoint.TAIL, Endpoint.ARROW)
    assert to_whydra_matrix(g).tolist() == [[0, 1], [-1, 0]]
    for m in ([[0, 1], [0, 0]], [[1, 0], [0, 0]], [[0, 3], [3, 0]]):
        try:
            from_whydra_matrix(m, ["A", "B"])
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted malformed matrix")
    print("Offline matrix tests passed: 9 endpoint pairs, reordering, invalid inputs")


def test_live():
    from whydra.evaluation.metrics import calculate_metrics

    for a, b in product([1, 2, 3], repeat=2):
        g = MixedGraph(["A", "B", "C"])
        g.add_edge("A", "B", Endpoint(a), Endpoint(b))
        w = to_whydra_graph(g, ["C", "B", "A"])
        assert w.graph_kind == "pag"
        assert np.array_equal(from_whydra_graph(w).matrix, g.matrix)
    dag, frames = demo_frames()
    inputs = split_frames(frames, [["A", "B", "C"], ["B", "C", "D"], ["C", "D", "E"]])
    ci = WhydraLocalCI()
    delta = []
    disagreements = 0
    for df in inputs:
        x, y, z = df.columns
        for cond in [(), (z,)]:
            p = ci(df, x, y, cond)
            q = fisher_z_test(df, x, y, cond)
            delta.append(abs(p - q))
            disagreements += int((p > 0.05) != (q > 0.05))
    print(
        "Whydra/native Fisher-Z fixture max delta:",
        max(delta),
        "disagreements:",
        disagreements,
    )
    assert max(delta) < 1e-8
    assert disagreements == 0
    native = IOD().fit(inputs)
    model = StandaloneIOD(ci_backend="native").fit(inputs)
    assert model.status_ == "ok"
    assert len(model.graphs_) == len(native.pags_) == 28
    assert {p.matrix.tobytes() for p in native.pags_} == {
        from_whydra_graph(w).matrix.tobytes() for w in model.graphs_
    }
    actual = StandaloneIOD(ci_backend="whydra").fit(inputs)
    print("Whydra-CIT full IOD:", actual.status_, len(actual.graphs_), "PAG")
    assert actual.status_ == "ok"
    assert len(actual.graphs_) == 28
    assert {p.matrix.tobytes() for p in native.pags_} == {
        p.matrix.tobytes() for p in actual.pags_
    }
    pooled_native = StandaloneIOD(
        ci_backend="native", ci_combination="homogeneous_pool"
    ).fit(inputs)
    pooled_whydra = StandaloneIOD(
        ci_backend="whydra", ci_combination="homogeneous_pool"
    ).fit(inputs)
    assert pooled_native.status_ == pooled_whydra.status_
    assert {p.matrix.tobytes() for p in pooled_native.pags_} == {
        p.matrix.tobytes() for p in pooled_whydra.pags_
    }
    print(
        "Homogeneous pool: native/Whydra parity",
        pooled_whydra.status_,
        len(pooled_whydra.pags_),
        "PAG",
    )
    target = true_pag(dag)
    rows = evaluate_whydra(target, actual.graphs_)
    defined = rows.adj_f1_defined.astype(bool)
    assert np.allclose(rows.loc[defined, "adj_f1"], rows.loc[defined, "iod_adj_f1"])
    scores = calculate_metrics(
        to_whydra_graph(target), actual.graphs_[0], truth_kind="pag", pag_proxy=False
    )
    assert scores["SHD"] == rows.iloc[0]["SHD"]
    assert scores["metric_mode"] == "pag"
    g = MixedGraph(["A", "B"])
    g.add_edge("A", "B", Endpoint.TAIL, Endpoint.ARROW)
    h = MixedGraph(["A", "B"])
    h.add_edge("A", "B", Endpoint.ARROW, Endpoint.TAIL)
    row = evaluate_whydra(g, [h]).iloc[0]
    assert row["SHD"] == 1
    assert row["iod_endpoint_shd"] == 2
    assert evaluate_whydra(g, []).empty
    print("Live Whydra integration tests passed")
