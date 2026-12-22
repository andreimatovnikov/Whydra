"""Bang & Didelez (2025), Example 1: ABC, BCD; sole observed CI B ⟂ C | A."""

import pandas as pd

from whydra.algorithms.iod._iod import MixedGraph, MultiDataset, iod_stage1
from whydra.algorithms.iod._iod_algorithm3 import iod_algorithm3
from whydra.algorithms.iod._iod_search import pag_key

from .test_independent_4nodes import QUERY_INDEX, IndependentCI, Q, V, as_key, census


def test_public_example_v035():
    scopes = ["ABC", "BCD"]
    sig = 1 << QUERY_INDEX[1, 2, 1]
    mask = sum(
        1 << i
        for i, (a, b, z) in enumerate(Q)
        if any(
            {V[a], V[b], *(V[j] for j in range(4) if z >> j & 1)} <= set(s)
            for s in scopes
        )
    )
    groups, _ = census()
    expected = {as_key(pag) for full, pag in groups.items() if full & mask == sig}
    assert len(expected) == 8
    for opt in (False, True):
        data = MultiDataset(
            [pd.DataFrame([[0] * len(s)], columns=pd.Index(list(s))) for s in scopes]
        )
        stage = iod_stage1(data, IndependentCI(data, sig), mode="sequential")
        r = iod_algorithm3(
            stage,
            MixedGraph,
            max_states=500000,
            timeout_seconds=30,
            constraint_prune=opt,
        )
        candidates = r["pags"]
        assert isinstance(candidates, list)
        assert {pag_key(g) for g in candidates} == expected
        print(
            "Published example:",
            "v035" if opt else "legacy search",
            len(candidates),
            "PAGs; exact independent equality",
        )
