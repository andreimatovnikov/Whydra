"""Small-graph reference search for IOD; not the optimized Algorithm 3."""

import math
from itertools import combinations

NONE, TAIL, ARROW, CIRCLE = 0, 1, 2, 3


class MAGView:
    def __init__(self, graph):
        self.nodes = tuple(graph.nodes)
        self.adj: dict[str, dict[str, int]] = {x: {} for x in self.nodes}
        self.anc = {x: {x} for x in self.nodes}
        self.concrete = True
        for x, y in graph.edges():
            a, b = int(graph.endpoint(x, y)), int(graph.endpoint(y, x))
            self.adj[x][y] = a
            self.adj[y][x] = b
            if a not in (TAIL, ARROW) or b not in (TAIL, ARROW):
                self.concrete = False
            if (a, b) == (TAIL, ARROW):
                self.anc[y].add(x)
            if (a, b) == (ARROW, TAIL):
                self.anc[x].add(y)
        # Transitive closure of directed ancestry, reflexive by convention.
        for k in self.nodes:
            for x in self.nodes:
                if k in self.anc[x]:
                    self.anc[x].update(self.anc[k])

    def paths(self, x, y):
        def visit(u, path, seen):
            if u == y:
                yield path
                return
            for v in self.adj[u]:
                if v not in seen:
                    yield from visit(v, (*path, v), seen | {v})

        yield from visit(x, (x,), {x})

    def collider(self, a, b, c):
        return self.adj[b][a] == ARROW and self.adj[b][c] == ARROW

    def require_concrete(self):
        if not self.concrete:
            raise ValueError("m-separation requires a concrete MAG, not a PAG")

    def _active_path(self, x, y, allowed_colliders, allowed_noncolliders):
        # Reject blocked prefixes immediately rather than enumerating all paths.
        def visit(u, path, seen):
            if u == y:
                return path
            for v in self.adj[u]:
                if v in seen:
                    continue
                if len(path) > 1:
                    allowed = (
                        allowed_colliders
                        if self.collider(path[-2], u, v)
                        else allowed_noncolliders
                    )
                    if u not in allowed:
                        continue
                r = visit(v, (*path, v), seen | {v})
                if r is not None:
                    return r
            return None

        return visit(x, (x,), {x})

    def m_separated(self, x, y, z=()):
        self.require_concrete()
        z = set(z)
        if x == y or x in z or y in z or not {x, y, *z} <= set(self.nodes):
            raise ValueError("Invalid separation query")
        if y in self.adj[x]:
            return False
        ancestors_z = set().union(*(self.anc[v] for v in z))
        return self._active_path(x, y, ancestors_z, set(self.nodes) - z) is None

    def inducing_path(self, x, y, latent=()):
        self.require_concrete()
        if y in self.adj[x]:
            return (x, y)
        return self._active_path(x, y, self.anc[x] | self.anc[y], set(latent))

    def is_ancestral(self):
        if not self.concrete:
            return False
        for x in self.nodes:
            for y, a in self.adj[x].items():
                b = self.adj[y][x]
                # An arrowhead at x prohibits x being an ancestor of y.
                if a == ARROW and x in self.anc[y]:
                    return False
                if a == b == TAIL and ARROW in self.adj[x].values():
                    return False
        return True

    def is_mag(self):
        return self.is_ancestral() and all(
            y in self.adj[x] or self.inducing_path(x, y) is None
            for x, y in combinations(self.nodes, 2)
        )


def m_separated(graph, x, y, z=()):
    return MAGView(graph).m_separated(x, y, z)


def inducing_path(graph, x, y, latent=()):
    return MAGView(graph).inducing_path(x, y, latent)


def is_mag(graph):
    return MAGView(graph).is_mag()


def ci_queries(nodes):
    nodes = tuple(sorted(nodes))
    for x, y in combinations(nodes, 2):
        rest = [v for v in nodes if v not in (x, y)]
        for k in range(len(rest) + 1):
            for z in combinations(rest, k):
                yield x, y, z


def observed_facts(data, ci):
    queries = sorted({q for vs in data.variable_sets for q in ci_queries(vs)})
    return {
        q: r.status.value == "independent"
        for q in queries
        if (r := ci.test(*q)).status.value != "unknown"
    }


def violations(graph, facts):
    view = MAGView(graph)
    return [
        (q, expected)
        for q, expected in facts.items()
        if view.m_separated(*q) != expected
    ]


def stage1_violations(graph, stage1):
    view = MAGView(graph)
    sep = [
        (i, x, y, s)
        for (i, (x, y)), s in stage1.sepsets.items()
        if not view.m_separated(x, y, s)
    ]
    ip = [
        (x, y, obs)
        for (x, y), obs in stage1.inducing_constraints
        if view.inducing_path(x, y, set(view.nodes) - set(obs)) is None
    ]
    return {"sepsets": sep, "inducing_paths": ip}


def dag_to_mixed(dag, graph_cls):
    g = graph_cls(dag.nodes)
    for x, y in dag.edges():
        g.add_edge(x, y, TAIL, ARROW)
    return g


def _scores(truth, pred):
    tp = len(truth & pred)
    fp = len(pred - truth)
    fn = len(truth - pred)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else math.nan,
        "recall": tp / (tp + fn) if tp + fn else math.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else math.nan,
    }


def structural_metrics(truth, pred):
    """Both graphs must have the same nodes and comparable graph representation.

    Endpoint metrics compare literal labels; no DAG-to-PAG conversion is done here.
    """
    if set(truth.nodes) != set(pred.nodes):
        raise ValueError("Different node sets")
    ts = {tuple(sorted(p)) for p in truth.edges()}
    ps = {tuple(sorted(p)) for p in pred.edges()}
    sk = _scores(ts, ps)
    out = {f"adj_{k}": v for k, v in sk.items()}
    n = len(truth.nodes)
    out["adj_tn"] = n * (n - 1) // 2 - len(ts | ps)
    out["adj_shd"] = sk["fp"] + sk["fn"]
    out["endpoint_shd"] = 2 * out["adj_shd"] + sum(
        truth.endpoint(a, b) != pred.endpoint(a, b)
        for x, y in ts & ps
        for a, b in [(x, y), (y, x)]
    )
    for mark, label in [(ARROW, "arrow"), (TAIL, "tail")]:

        def endpoints(g, *, mark=mark):
            return {
                (a, b)
                for x, y in g.edges()
                for a, b in [(x, y), (y, x)]
                if g.endpoint(a, b) == mark
            }

        out.update(
            {
                f"{label}_{k}": v
                for k, v in _scores(endpoints(truth), endpoints(pred)).items()
            }
        )
    return out
