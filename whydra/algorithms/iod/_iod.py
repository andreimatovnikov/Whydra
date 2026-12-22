"""Experimental small-graph IOD pipeline (Tillman & Spirtes, 2011).

Algorithm 2 uses stable adjacency-level deletions and simple-path PossSep.
Not a certified implementation; independent iid Gaussian data for default CI.
"""

from dataclasses import dataclass
from enum import Enum, IntEnum
from itertools import combinations
from time import perf_counter
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy.special import gammaincc
from scipy.stats import norm

from ._iod_algorithm3 import iod_algorithm3
from ._iod_consistency import certificates, local_mag_feasibility
from ._iod_reference import MAGView, observed_facts
from ._iod_search import key, poss_sep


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
        return Endpoint(self.matrix[self.index[x], self.index[y]])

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

    def is_collider(self, x, z, y):
        return self.endpoint(z, x) == self.endpoint(z, y) == Endpoint.ARROW

    def copy(self):
        g = MixedGraph(self.nodes)
        g.matrix = self.matrix.copy()
        return g

    def to_networkx(self):
        g = nx.Graph()
        g.add_nodes_from(self.nodes)
        g.add_edges_from(self.edges())
        return g

    def __repr__(self):
        left = {1: "-", 2: "<", 3: "o"}
        right = {1: "-", 2: ">", 3: "o"}
        return (
            "\n".join(
                f"{x} {left[self.endpoint(x, y)]}-{right[self.endpoint(y, x)]} {y}"
                for x, y in self.edges()
            )
            or "(empty graph)"
        )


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
                or not all(isinstance(c, str) for c in df.columns)
            ):
                raise ValueError(
                    "Expected nonempty DataFrames with unique string columns"
                )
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
    xy = a[:, :2]
    if z:
        design = np.column_stack([np.ones(n), a[:, 2:]])
        if np.linalg.matrix_rank(design) < design.shape[1]:
            raise ValueError("Singular conditioning set")
        xy = xy - design @ np.linalg.lstsq(design, xy, rcond=None)[0]
    if np.any(np.std(xy, axis=0) < 1e-12):
        raise ValueError("Degenerate residual variance")
    r = np.clip(np.corrcoef(xy.T)[0, 1], -1 + 1e-15, 1 - 1e-15)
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

    @property
    def k(self):
        return len(self.dataset_ids)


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


class OracleCI:
    """For correctness tests only: exact separation in known ground-truth MAG."""

    def __init__(self, data, mag):
        self.data = data
        self.view = MAGView(mag)
        self.cache = {}
        self.calls = 0
        self.local_calls = 0
        if set(mag.nodes) != set(data.variables) or not self.view.is_mag():
            raise ValueError("Oracle requires a MAG on union of columns")

    def test(self, x, y, z=()):
        x, y = sorted((x, y))
        z = tuple(sorted(set(z)))
        k = (x, y, z)
        self.calls += 1
        if k not in self.cache:
            ids = tuple(self.data.available_datasets(x, y, z))
            s = (
                CIStatus.UNKNOWN
                if not ids
                else (
                    CIStatus.INDEPENDENT
                    if self.view.m_separated(x, y, z)
                    else CIStatus.DEPENDENT
                )
            )
            self.cache[k] = CIResult(s, None, None, ids, ())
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


def learn_local_skeleton(variables, ci, mode="stable", max_cond_size=None):
    if mode in ("sequential", "max_p"):
        return _alternative_local_skeleton(variables, ci, mode, max_cond_size)
    if mode != "stable":
        raise ValueError(f"Unknown stage2 mode: {mode}")
    g = MixedGraph(variables, complete=True)
    seps = {}
    for depth in range(
        max(0, len(g.nodes) - 1)
        if max_cond_size is None
        else min(max(0, len(g.nodes) - 1), max_cond_size + 1)
    ):
        adj = {x: g.neighbors(x) for x in g.nodes}
        rem = {}
        has = False
        for x, y in g.edges():
            tested = set()
            for a, b in [(x, y), (y, x)]:
                candidates = sorted(adj[a] - {b})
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
        for (x, y), separator in rem.items():
            g.remove_edge(x, y)
            seps[x, y] = separator
        if not has:
            break
    return g, seps


def _alternative_local_skeleton(variables, ci, mode, max_cond_size=None):
    g = MixedGraph(variables, complete=True)
    seps = {}
    for depth in range(
        max(0, len(g.nodes) - 1)
        if max_cond_size is None
        else min(max(0, len(g.nodes) - 1), max_cond_size + 1)
    ):
        snapshot = {v: g.neighbors(v) for v in g.nodes}
        pending = {}
        has = False
        for x, y in g.edges():
            hits = []
            tested = set()
            for a, b in ((x, y), (y, x)):
                adj = g.neighbors(a) if mode == "sequential" else snapshot[a]
                candidates = sorted(adj - {b})
                if len(candidates) < depth:
                    continue
                has = True
                for s in combinations(candidates, depth):
                    if s in tested:
                        continue
                    tested.add(s)
                    r = ci.test(x, y, s)
                    if r.status == CIStatus.INDEPENDENT:
                        hits.append((s, r.p_value))
                        if mode != "max_p":
                            break
                if hits and mode != "max_p":
                    break
            if hits:
                s = (
                    hits[0][0]
                    if mode != "max_p"
                    else max(hits, key=lambda h: h[1] if h[1] is not None else 0.0)[0]
                )
                if mode == "sequential":
                    g.remove_edge(x, y)
                    seps[key(x, y)] = frozenset(s)
                else:
                    pending[key(x, y)] = frozenset(s)
        for (x, y), separator in pending.items():
            g.remove_edge(x, y)
            seps[x, y] = separator
        if not has:
            break
    return g, seps


def refine_local_skeleton(g, seps, ci, max_cond_size=None):
    # Sequential PossSep refinement, matching prior notebook.
    for x, y in g.edges():
        candidates = sorted(poss_sep(g, x, y))
        found = False
        for depth in range(
            len(candidates) + 1
            if max_cond_size is None
            else min(len(candidates), max_cond_size) + 1
        ):
            for s in combinations(candidates, depth):
                if ci.test(x, y, s).status == CIStatus.INDEPENDENT:
                    g.remove_edge(x, y)
                    seps[x, y] = frozenset(s)
                    found = True
                    break
            if found:
                break
    return g, seps


def iod_stage1(data, ci, mode="stable", max_cond_size=None, skip_poss_sep=False):
    g = MixedGraph(data.variables, complete=True)
    local = []
    seps = {}
    ip: list[tuple[tuple[str, ...], frozenset[str]]] = []
    for i, vs in enumerate(data.variable_sets):
        h, s = learn_local_skeleton(vs, ci, mode, max_cond_size)
        orient_colliders(h, s)
        if not skip_poss_sep:
            refine_local_skeleton(h, s, ci, max_cond_size)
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
    """fit returns self; empty is distinct from timeout/error; no partial PAG results.

    timeout_seconds is a cooperative Algorithm 3 budget, not a hard fit deadline.
    enforce_all_ci is diagnostic, stronger than the original finite-sample algorithm.
    oracle_mag is exclusively for tests; never use to estimate statistical performance.
    """

    def __init__(
        self,
        alpha=0.05,
        local_test=fisher_z_test,
        max_nodes=8,
        max_states=1_000_000,
        timeout_seconds=120,
        enforce_all_ci=False,
        use_remedges=True,
        stage2_mode="stable",
        check_consistency=False,
        prune=True,
        ci_combination="fisher",
        constraint_prune=True,
        literal_tail=False,
    ):
        if stage2_mode not in ("stable", "sequential", "max_p"):
            raise ValueError("Invalid stage2_mode")
        self.stage2_mode = stage2_mode
        self.check_consistency = bool(check_consistency)
        self.prune = bool(prune)
        self.constraint_prune = bool(constraint_prune)
        self.literal_tail = literal_tail
        if ci_combination not in ("fisher", "homogeneous_pool"):
            raise ValueError("Invalid CI combination")
        self.ci_combination = ci_combination
        self.alpha = alpha
        self.local_test = local_test
        self.max_nodes = max_nodes
        self.max_states = max_states
        self.timeout_seconds = timeout_seconds
        self.enforce_all_ci = enforce_all_ci
        self.use_remedges = use_remedges

    def fit(self, datasets, *, oracle_mag=None):
        self.pags_: list[MixedGraph] = []
        self.representatives_: list[MixedGraph] = []
        self.partial_pags_: list[MixedGraph] = []
        self.partial_representatives_: list[MixedGraph] = []
        self.stage1_ = None
        self.ci_: OracleCI | PooledCITest | None = None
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
            if oracle_mag is not None:
                self.ci_ = OracleCI(data, oracle_mag)
            elif self.ci_combination == "homogeneous_pool":
                from ._iod_homogeneous_ci import HomogeneousPooledCI

                self.ci_ = HomogeneousPooledCI(data, self.alpha, self.local_test)
            else:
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
            phase = "all_ci"
            facts = observed_facts(data, self.ci_) if self.enforce_all_ci else None
            phase = "stage2_search"
            self.result_ = iod_algorithm3(
                self.stage1_,
                MixedGraph,
                max_nodes=self.max_nodes,
                max_states=self.max_states,
                timeout_seconds=self.timeout_seconds,
                facts=facts,
                use_remedges=self.use_remedges,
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
                oracle=oracle_mag is not None,
                stage2_mode=self.stage2_mode,
                prune=self.prune,
                ci_combination=self.ci_combination,
                constraint_prune=self.constraint_prune,
            )
        return self
