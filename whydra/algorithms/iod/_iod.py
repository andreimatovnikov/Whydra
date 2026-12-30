"""Experimental small-graph IOD pipeline (Tillman & Spirtes, 2011).

Algorithm 2 supports sequential and stable adjacency-level deletions.
Not a certified implementation; independent iid Gaussian data for default CI.
"""

from dataclasses import dataclass
from enum import Enum, IntEnum
from itertools import combinations
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaincc
from scipy.stats import norm

from ._iod_algorithm3 import iod_algorithm3
from ._iod_consistency import certificates, local_mag_feasibility
from ._iod_search import key, poss_sep, validate_search_limits


class Endpoint(IntEnum):
    NONE = 0
    TAIL = 1
    ARROW = 2
    CIRCLE = 3


class MixedGraph:
    def __init__(self, nodes, complete=False):
        self.nodes = tuple(sorted(set(nodes)))
        self.index = {v: i for i, v in enumerate(self.nodes)}
        self.matrix = np.zeros((len(self.nodes), len(self.nodes)), dtype=np.int8)
        if complete:
            for x, y in combinations(self.nodes, 2):
                self.add_edge(x, y)

    def add_edge(self, x, y, at_x=Endpoint.CIRCLE, at_y=Endpoint.CIRCLE):
        if x == y or at_x not in (1, 2, 3) or at_y not in (1, 2, 3):
            raise ValueError("Invalid edge")
        i, j = self.index[x], self.index[y]
        self.matrix[i, j] = at_x
        self.matrix[j, i] = at_y

    def remove_edge(self, x, y):
        i, j = self.index[x], self.index[y]
        self.matrix[i, j] = self.matrix[j, i] = 0

    def endpoint(self, x, y):
        return Endpoint(int(self.matrix[self.index[x], self.index[y]]))

    def adjacent(self, x, y):
        return bool(self.endpoint(x, y))

    def set_endpoint(self, x, y, mark):
        if not self.adjacent(x, y) or mark not in (1, 2, 3):
            raise ValueError("Invalid endpoint")
        self.matrix[self.index[x], self.index[y]] = mark

    def neighbors(self, x):
        return {self.nodes[j] for j in np.flatnonzero(self.matrix[self.index[x]])}

    def edges(self):
        return [
            (self.nodes[i], self.nodes[j])
            for i, j in zip(*np.nonzero(np.triu(self.matrix, 1)), strict=False)
        ]

    def copy(self):
        g = MixedGraph(self.nodes)
        g.matrix = self.matrix.copy()
        return g


class MultiDataset:
    def __init__(self, datasets):
        self.datasets = list(datasets)
        if not self.datasets:
            raise ValueError("No datasets")
        for df in self.datasets:
            if (
                not isinstance(df, pd.DataFrame)
                or df.empty
                or not df.columns.is_unique
                or not all(isinstance(c, str) and c for c in df.columns)
            ):
                raise ValueError(
                    "Expected nonempty DataFrames with unique nonempty string columns"
                )
            if (
                any(
                    not pd.api.types.is_numeric_dtype(dtype)
                    or pd.api.types.is_complex_dtype(dtype)
                    for dtype in df.dtypes
                )
                or not np.isfinite(df.to_numpy(dtype=float, na_value=np.nan)).all()
            ):
                raise ValueError("Expected finite real numeric data")
        self.variable_sets = [set(df.columns) for df in self.datasets]
        self.variables = sorted(set().union(*self.variable_sets))
        self.variable_set = set(self.variables)

    def available_datasets(self, x, y, z=()):
        required = {x, y, *z}
        return [i for i, vs in enumerate(self.variable_sets) if required <= vs]

    def is_testable(self, x, y, z=()):
        return bool(self.available_datasets(x, y, z))


def fisher_z_test(df, x, y, z=()):
    z = tuple(z)
    a = df[[x, y, *z]].to_numpy(dtype=float)
    n = len(a)
    if n <= len(z) + 3 or not np.isfinite(a).all():
        raise ValueError("Insufficient or nonfinite data")
    # Normalize before centering to avoid an absolute residual-variance cutoff.
    scale = np.max(np.abs(a), axis=0)
    if np.any(scale == 0):
        raise ValueError("Degenerate column variance")
    a = a / scale
    centered = a - a.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    if np.any(norms == 0):
        raise ValueError("Degenerate column variance")
    standardized = centered / norms
    corr = standardized.T @ standardized
    eigenvalues = np.linalg.eigvalsh(corr)
    if eigenvalues[0] <= eigenvalues[-1] * 1e-12:
        raise ValueError(
            "Fisher-Z correlation submatrix is singular or ill-conditioned"
        )
    inv = np.linalg.inv(corr)
    r = np.clip(-inv[0, 1] / np.sqrt(inv[0, 0] * inv[1, 1]), -0.9999999, 0.9999999)
    return float(2 * norm.sf(abs(np.sqrt(n - len(z) - 3) * np.arctanh(r))))


class CIStatus(Enum):
    INDEPENDENT = "independent"
    DEPENDENT = "dependent"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CIResult:
    status: CIStatus
    p_value: float | None
    statistic: float | None
    dataset_ids: tuple
    local_p_values: tuple


class PooledCITest:
    def __init__(self, data, alpha=0.05, local_test=fisher_z_test):
        if not 0 < alpha < 1:
            raise ValueError("Invalid alpha")
        self.data = data
        self.alpha = alpha
        self.local_test = local_test
        self.cache = {}
        self.calls = 0
        self.local_calls = 0

    def test(self, x, y, z=()):
        z = tuple(sorted(set(z)))
        x, y = sorted((x, y))
        self.calls += 1
        if x == y or x in z or y in z or not {x, y, *z} <= self.data.variable_set:
            raise ValueError("Invalid CI query")
        k = (x, y, z)
        if k not in self.cache:
            ids = tuple(self.data.available_datasets(x, y, z))
            if not ids:
                r = CIResult(CIStatus.UNKNOWN, None, None, (), ())
            else:
                p = tuple(
                    float(self.local_test(self.data.datasets[i], x, y, z)) for i in ids
                )
                self.local_calls += len(ids)
                if any(not np.isfinite(v) or not 0 <= v <= 1 for v in p):
                    raise ValueError("Invalid p-value")
                t = float(-2 * np.log(np.maximum(p, np.finfo(float).tiny)).sum())
                v = float(gammaincc(len(p), t / 2))
                if len(p) == 1:
                    v = p[0]
                r = CIResult(
                    CIStatus.INDEPENDENT if v > self.alpha else CIStatus.DEPENDENT,
                    v,
                    t,
                    ids,
                    p,
                )
            self.cache[k] = r
        return self.cache[k]


@dataclass
class IODStage1Result:
    global_graph: MixedGraph
    local_graphs: list
    sepsets: dict
    inducing_constraints: list


def unshielded_triples(g):
    return [
        (x, z, y)
        for z in g.nodes
        for x, y in combinations(sorted(g.neighbors(z)), 2)
        if not g.adjacent(x, y)
    ]


def orient_colliders(g, seps):
    for x, z, y in unshielded_triples(g):
        if key(x, y) in seps and z not in seps[key(x, y)]:
            g.set_endpoint(z, x, Endpoint.ARROW)
            g.set_endpoint(z, y, Endpoint.ARROW)
    return g


def learn_local_skeleton(variables, ci, mode="stable"):
    """Delete immediately in sequential mode or after each depth in stable mode."""
    if mode not in ("sequential", "stable"):
        raise ValueError("Invalid skeleton mode")
    g = MixedGraph(variables, complete=True)
    seps = {}
    for depth in range(len(g.nodes) - 1):
        adj = {x: g.neighbors(x) for x in g.nodes} if mode == "stable" else None
        rem = {}
        has = False
        for x, y in g.edges():
            tested = set()
            for a, b in [(x, y), (y, x)]:
                neighbors = adj[a] if adj is not None else g.neighbors(a)
                candidates = sorted(neighbors - {b})
                if len(candidates) < depth:
                    continue
                has = True
                for s in combinations(candidates, depth):
                    if s in tested:
                        continue
                    tested.add(s)
                    if ci.test(a, b, s).status == CIStatus.INDEPENDENT:
                        rem[key(a, b)] = frozenset(s)
                        break
                if key(a, b) in rem:
                    break
            if adj is None and (x, y) in rem:
                g.remove_edge(x, y)
                seps[x, y] = rem.pop((x, y))
        for (x, y), separator in rem.items():
            g.remove_edge(x, y)
            seps[x, y] = separator
        if not has:
            break
    return g, seps


def refine_local_skeleton(g, seps, ci):
    for x, y in g.edges():
        candidates = sorted(poss_sep(g, x, y))
        found = False
        for depth in range(len(candidates) + 1):
            for s in combinations(candidates, depth):
                if ci.test(x, y, s).status == CIStatus.INDEPENDENT:
                    g.remove_edge(x, y)
                    seps[x, y] = frozenset(s)
                    found = True
                    break
            if found:
                break
    return g, seps


def iod_stage1(data, ci, mode="stable"):
    g = MixedGraph(data.variables, complete=True)
    local = []
    seps = {}
    ip: list[tuple[tuple[str, ...], frozenset[str]]] = []
    for i, vs in enumerate(data.variable_sets):
        h, s = learn_local_skeleton(vs, ci, mode)
        orient_colliders(h, s)
        refine_local_skeleton(h, s, ci)
        for (x, y), z in s.items():
            seps[i, (x, y)] = z
            g.remove_edge(x, y)
        ip.extend((pair, frozenset(vs)) for pair in h.edges())
        for x, z, y in unshielded_triples(h):
            if key(x, y) in s and z not in s[key(x, y)]:
                for v in (x, y):
                    if g.adjacent(z, v):
                        g.set_endpoint(z, v, Endpoint.ARROW)
        local.append(h)
    return IODStage1Result(g, local, seps, ip)


class IOD:
    """Fit IOD with a cooperative global search budget."""

    def __init__(
        self,
        alpha=0.05,
        local_test=fisher_z_test,
        max_nodes=8,
        max_states=1_000_000,
        timeout_seconds=120,
        stage2_mode="stable",
        check_consistency=False,
        prune=True,
        constraint_prune=True,
        literal_tail=False,
    ):
        validate_search_limits(max_nodes, max_states, timeout_seconds)
        if stage2_mode not in ("stable", "sequential"):
            raise ValueError("Invalid stage2_mode")
        self.stage2_mode = stage2_mode
        self.check_consistency = bool(check_consistency)
        self.prune = bool(prune)
        self.constraint_prune = bool(constraint_prune)
        self.literal_tail = literal_tail
        self.alpha = alpha
        self.local_test = local_test
        self.max_nodes = max_nodes
        self.max_states = max_states
        self.timeout_seconds = timeout_seconds

    def fit(self, datasets):
        self.pags_: list[MixedGraph] = []
        self.representatives_: list[MixedGraph] = []
        self.partial_pags_: list[MixedGraph] = []
        self.partial_representatives_: list[MixedGraph] = []
        self.stage1_ = None
        self.ci_: PooledCITest | None = None
        self.result_: dict[str, Any] | None = None
        self.status_ = "running"
        self.fit_time_ = None
        self.diagnostics_: dict[str, Any] = {}
        start = perf_counter()
        phase = "input"
        try:
            data = MultiDataset(datasets)
            if len(data.variables) > self.max_nodes:
                raise ValueError("Small graph limit exceeded")
            self.ci_ = PooledCITest(data, self.alpha, self.local_test)
            phase = "stage1"
            t = perf_counter()
            self.stage1_ = iod_stage1(data, self.ci_, self.stage2_mode)
            self.diagnostics_["stage1_seconds"] = perf_counter() - t
            if self.check_consistency:
                phase = "consistency_check"

                report = certificates(self.stage1_)
                self.diagnostics_["consistency"] = report
                if report["status"] == "inconsistent":
                    self.result_ = {
                        "pags": [],
                        "representatives": [],
                        "n_pags": 0,
                        "complete": True,
                        "fit_seconds": 0.0,
                        "states": 0,
                        "skeletons": 0,
                        "collider_branches": 0,
                    }
                    self.status_ = "empty"
                    self.diagnostics_.update(
                        search_seconds=0.0,
                        empty_reason="certified_incompatible_constraints",
                        complete=True,
                        states=0,
                        skeletons=0,
                        collider_branches=0,
                    )
                    return self
            phase = "stage2_search"
            self.result_ = iod_algorithm3(
                self.stage1_,
                MixedGraph,
                max_nodes=self.max_nodes,
                max_states=self.max_states,
                timeout_seconds=self.timeout_seconds,
                prune=self.prune,
                constraint_prune=self.constraint_prune,
                literal_tail=self.literal_tail,
            )
            self.pags_ = self.result_["pags"]
            self.representatives_ = self.result_["representatives"]
            self.status_ = "ok" if self.pags_ else "empty"
            self.diagnostics_.update(
                {
                    k: v
                    for k, v in self.result_.items()
                    if k not in ("pags", "representatives", "fit_seconds")
                }
            )
            self.diagnostics_["search_seconds"] = self.result_["fit_seconds"]
            if self.check_consistency and self.status_ == "empty":
                phase = "consistency_check"
                try:
                    report = local_mag_feasibility(self.stage1_)
                    self.diagnostics_["local_feasibility"] = report
                    self.diagnostics_["empty_reason"] = (
                        "certified_incompatible_constraints"
                        if report["status"] == "inconsistent"
                        else "unresolved"
                    )
                except Exception as exc:
                    self.diagnostics_["local_feasibility_error"] = str(exc)
                    self.diagnostics_["empty_reason"] = "unresolved"
        except TimeoutError as exc:
            self.diagnostics_.update(getattr(exc, "search_diagnostics", {}))
            self.partial_pags_ = getattr(exc, "partial_pags", [])
            self.partial_representatives_ = getattr(exc, "partial_representatives", [])
            self.status_ = "timeout"
            self.diagnostics_["failed_phase"] = phase
            raise
        except Exception:
            self.status_ = "error"
            self.diagnostics_["failed_phase"] = phase
            raise
        finally:
            self.fit_time_ = perf_counter() - start
            self.diagnostics_.update(
                status=self.status_,
                fit_seconds=self.fit_time_,
                n_pags=len(self.pags_),
                ci_calls=self.ci_.calls if self.ci_ else 0,
                unique_ci_queries=len(self.ci_.cache) if self.ci_ else 0,
                local_ci_calls=self.ci_.local_calls if self.ci_ else 0,
                stage2_mode=self.stage2_mode,
                prune=self.prune,
                ci_combination="fisher",
                constraint_prune=self.constraint_prune,
            )
        return self
