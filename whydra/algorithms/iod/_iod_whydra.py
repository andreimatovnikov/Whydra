"""Optional Whydra bridge; the complete IOD v0.3 search is unchanged."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from whydra.algorithms.graph_core import GeneralGraph
import numpy as np
import pandas as pd

from ._iod import IOD, Endpoint, MixedGraph, fisher_z_test
from ._iod_reference import structural_metrics


def _names(names):
    names = list(names)
    if (
        not names
        or any(not isinstance(n, str) or not n for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Expected unique nonempty string node names")
    return names


def _matrix(matrix, n, codes):
    a = np.asarray(matrix)
    if a.shape != (n, n) or not np.isin(a, codes).all():
        raise ValueError("Invalid endpoint matrix shape or codes")
    if np.any(np.diag(a)) or not np.array_equal(a != 0, a.T != 0):
        raise ValueError("Invalid diagonal or one-sided edge")
    return a.astype(int)


def to_whydra_matrix(graph, node_names=None):
    """IOD row endpoint -> Whydra column endpoint, with explicit name alignment."""
    names = _names(graph.nodes if node_names is None else node_names)
    if set(names) != set(graph.nodes):
        raise ValueError("Node sets differ")
    a = _matrix(graph.matrix, len(names), [0, 1, 2, 3])
    order = [graph.index[n] for n in names]
    return np.array([0, -1, 1, 2])[a[np.ix_(order, order)]].T.copy()


def from_whydra_matrix(matrix, node_names):
    names = _names(node_names)
    a = _matrix(matrix, len(names), [-1, 0, 1, 2])
    g = MixedGraph(names)
    decode = {-1: Endpoint.TAIL, 1: Endpoint.ARROW, 2: Endpoint.CIRCLE}
    for i, j in combinations(range(len(names)), 2):
        if a[i, j]:
            g.add_edge(names[i], names[j], decode[a[j, i]], decode[a[i, j]])
    return g


def to_whydra_graph(graph, node_names=None):
    from whydra.evaluation.graph_utils import (
        get_adj_matrix,
        pag_matrix_to_general_graph,
    )

    names = _names(graph.nodes if node_names is None else node_names)
    matrix = to_whydra_matrix(graph, names)
    result = pag_matrix_to_general_graph(matrix, names)
    result.graph_kind = "pag"
    if [n.get_name() for n in result.get_nodes()] != names or not np.array_equal(
        get_adj_matrix(result), matrix
    ):
        raise RuntimeError("Whydra conversion did not preserve names or endpoints")
    return result


def from_whydra_graph(graph):
    from whydra.evaluation.graph_utils import get_adj_matrix

    return from_whydra_matrix(
        get_adj_matrix(graph), [n.get_name() for n in graph.get_nodes()]
    )


class WhydraLocalCI:
    """One Whydra CIT per DataFrame, per fit; no global pooling of raw rows."""

    def __init__(self, method="fisherz", cache_size=100000):
        from whydra.algorithms.graph_core import CIT

        self._factory = CIT
        self.method, self.cache_size = method, cache_size
        self._tests = {}

    def __call__(self, df, x, y, z=()):
        key = id(df)
        if key not in self._tests:
            index = {n: i for i, n in enumerate(df.columns)}
            tester = self._factory(
                df.to_numpy(copy=True),
                method=self.method,
                strict_degenerate=True,
                cache_size=self.cache_size,
            )
            self._tests[key] = (df, index, tester)
        _, index, test = self._tests[key]
        if self.method == "fisherz" and len(df) <= len(z) + 3:
            raise ValueError("Insufficient observations for Fisher-Z")
        p = float(test(index[x], index[y], [index[n] for n in z]))
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Whydra CIT returned invalid p-value")
        return p


class StandaloneIOD:
    """Whydra-style multi-dataset facade; intentionally not CausalAlgorithm.

    run(datasets) returns list[GeneralGraph], not a single graph. Input is a
    sequence of independent DataFrames with shared variable names. No fallback
    to Lite, automatic candidate choice, or relaxation of search constraints.
    """

    def __init__(
        self,
        *,
        profile: Literal["default", "paper_2011"] = "default",
        alpha: float = 0.05,
        indep_test: str = "fisherz",
        ci_backend: str = "whydra",
        n_jobs: int = 1,
        ci_cache_size: int = 100000,
        **iod_options: Any,
    ) -> None:
        self.graphs_: list[GeneralGraph] = []
        self.status_: str = "unfitted"
        self.diagnostics_: dict[str, Any] = {}
        self.model_: IOD | None = None
        if profile not in ("default", "paper_2011"):
            raise ValueError("profile must be default or paper_2011")
        self.profile = profile
        if profile == "paper_2011":
            if indep_test != "fisherz":
                raise ValueError("paper_2011 requires indep_test='fisherz'")
            settings: dict[str, Any] = {
                "ci_combination": "fisher",
                "stage2_mode": "sequential",
                "use_remedges": True,
                "enforce_all_ci": False,
                "check_consistency": False,
                "prune": False,
                "constraint_prune": False,
            }
            for name, value in settings.items():
                if name in iod_options and iod_options[name] != value:
                    raise ValueError(f"paper_2011 requires {name}={value!r}")
            iod_options.update(settings)
        if "literal_tail" in iod_options:
            raise ValueError("Choose profile instead of literal_tail")
        if n_jobs != 1:
            raise NotImplementedError("Parallel full IOD not implemented")
        if ci_backend not in ("whydra", "native"):
            raise ValueError("ci_backend must be whydra or native")
        if ci_backend == "native" and indep_test != "fisherz":
            raise ValueError("Native backend supports only fisherz")
        if "local_test" in iod_options:
            raise ValueError("Choose ci_backend instead of local_test")
        self.alpha, self.indep_test, self.ci_backend = alpha, indep_test, ci_backend
        self.ci_cache_size, self.iod_options = ci_cache_size, dict(iod_options)

    def fit(self, datasets: Sequence[pd.DataFrame]) -> StandaloneIOD:
        """Fit independent samples and reset results from any previous call."""
        self.graphs_ = []
        self.model_ = None
        self.status_ = "running"
        self.diagnostics_ = {}
        try:
            if isinstance(datasets, pd.DataFrame):
                raise TypeError("Pass a list of DataFrames, even for one dataset")
            test = (
                WhydraLocalCI(self.indep_test, self.ci_cache_size)
                if self.ci_backend == "whydra"
                else fisher_z_test
            )
            self.model_ = IOD(
                alpha=self.alpha,
                local_test=test,
                literal_tail=self.profile == "paper_2011",
                **self.iod_options,
            )
            self.model_.fit(datasets)
            self.graphs_ = [to_whydra_graph(p) for p in self.model_.pags_]
            self.status_ = self.model_.status_
        except Exception as exc:
            self.status_ = "error"
            if isinstance(exc, TimeoutError):
                self.status_ = (
                    "partial_pag"
                    if self.model_ and self.model_.partial_pags_
                    else "timeout"
                )
            self.graphs_ = []
            raise
        finally:
            self.diagnostics_ = dict(getattr(self.model_, "diagnostics_", {}))
            self.diagnostics_.update(
                adapter_status=self.status_,
                ci_backend=self.ci_backend,
                profile=self.profile,
            )
        return self

    def run(self, datasets: Sequence[pd.DataFrame]) -> list[GeneralGraph]:
        """Return all complete candidates or raise on interruption."""
        return self.fit(datasets).graphs_

    @property
    def partial_graphs_(self) -> list[GeneralGraph]:
        """Convert candidates saved before interruption only on explicit request."""
        if self.model_ is None:
            return []
        return [to_whydra_graph(g) for g in self.model_.partial_pags_]

    @property
    def pags_(self) -> list[MixedGraph]:
        """Return complete internal PAGs for diagnostics."""
        return self.model_.pags_ if self.model_ is not None else []


def evaluate_whydra(truth_pag, candidates):
    """PAG-vs-PAG metrics from Whydra itself, plus namespaced local supplements.

    Empty candidate lists stay empty; missing results are not edgeless graphs.
    No implicit conversion to CPDAG; caller supplies comparable reference PAG.
    """
    from whydra.evaluation.metrics import compute_metrics_from_endpoint_matrices

    if not isinstance(truth_pag, MixedGraph):
        truth_pag = from_whydra_graph(truth_pag)
    names = truth_pag.nodes
    target = to_whydra_matrix(truth_pag, names)
    rows = []
    for i, candidate in enumerate(candidates):
        g = (
            candidate
            if isinstance(candidate, MixedGraph)
            else from_whydra_graph(candidate)
        )
        native = compute_metrics_from_endpoint_matrices(
            target, to_whydra_matrix(g, names)
        )
        extra = structural_metrics(truth_pag, g)
        rows.append(
            {"candidate_id": i, **native, **{"iod_" + k: v for k, v in extra.items()}}
        )
    return pd.DataFrame(rows)
