"""Deterministic fixtures for the IOD tests."""

import networkx as nx
import numpy as np
import pandas as pd

from whydra.algorithms.iod._iod import IOD, Endpoint, MixedGraph
from whydra.algorithms.iod._iod_reference import MAGView, stage1_violations


def demo_frames(n=1000, seeds=(1, 2, 3)):
    dag = nx.DiGraph([("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("D", "E")])
    frames = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        a = rng.normal(size=n)
        b = 0.8 * a + rng.normal(size=n)
        c = 0.9 * a + rng.normal(size=n)
        d = 0.7 * b + 0.6 * c + rng.normal(size=n)
        e = 0.8 * d + rng.normal(size=n)
        frames.append(pd.DataFrame({"A": a, "B": b, "C": c, "D": d, "E": e}))
    return dag, frames


def true_pag(dag, **iod_options):
    """Full-information CI oracle. Uses same orientation code; cross-check small fixtures."""
    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError("Expected DAG")
    mag = MixedGraph(dag.nodes)
    for x, y in dag.edges:
        mag.add_edge(x, y, Endpoint.TAIL, Endpoint.ARROW)

    view = MAGView(mag)

    def oracle(df, x, y, z):
        return float(view.m_separated(x, y, z))

    dummy = pd.DataFrame(np.zeros((1, len(dag))), columns=pd.Index(sorted(dag.nodes)))
    model = IOD(local_test=oracle, **iod_options).fit([dummy])
    if len(model.pags_) != 1:
        raise RuntimeError("Full-observation oracle must return exactly one PAG")
    if any(stage1_violations(mag, model.stage1_).values()):
        raise RuntimeError("Oracle stage constraints inconsistent with true MAG")
    return model.pags_[0]


def split_frames(frames, column_sets):
    frames = list(frames)
    column_sets = [list(v) for v in column_sets]
    if not frames or len(frames) != len(column_sets):
        raise ValueError("One subset per frame required")
    nodes = set(frames[0].columns)
    if any(set(f.columns) != nodes for f in frames):
        raise ValueError("Full frames must have identical column sets")
    if any(not c or len(set(c)) != len(c) or not set(c) <= nodes for c in column_sets):
        raise ValueError("Invalid column subsets")
    if set().union(*map(set, column_sets)) != nodes:
        raise ValueError("Column sets must cover all truth nodes")
    return [f.loc[:, c].copy() for f, c in zip(frames, column_sets, strict=False)]
