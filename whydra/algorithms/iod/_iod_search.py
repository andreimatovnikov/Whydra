"""Skeleton and path helpers for IOD."""

from math import isfinite
from numbers import Integral, Real

from ._iod_reference import ARROW


def validate_search_limits(max_nodes, max_states, timeout_seconds):
    """Reject nonfinite and nonpositive budgets before any search or CI test."""
    for name, value in (("max_nodes", max_nodes), ("max_states", max_states)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, Real)
        or not isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be finite and positive")


def key(x, y):
    return tuple(sorted((x, y)))


def poss_sep(graph, x, y, tick=lambda: None):
    """Find possible separators by extending eligible path prefixes."""
    adj: dict[str, set[str]] = {v: set() for v in graph.nodes}
    for a, b in graph.edges():
        adj[a].add(b)
        adj[b].add(a)
    target = set(graph.nodes) - {x, y}
    out: set[str] = set()
    if y in adj[x]:
        import networkx as nx

        h = nx.Graph()
        h.add_nodes_from(graph.nodes)
        h.add_edges_from(graph.edges())
        target = next(
            (
                set(c) - {x, y}
                for c in nx.biconnected_components(h)
                if x in c and y in c
            ),
            set(),
        )

    def reachable(start, end, blocked):
        seen = set(blocked) | {start}
        todo = [start]
        while todo:
            tick()
            u = todo.pop()
            if u == end:
                return True
            nxt = adj[u] - seen
            seen.update(nxt)
            todo.extend(sorted(nxt, reverse=True))
        return False

    def visit(path, used, end):
        tick()
        if out == target:
            return
        u = path[-1]
        for v in sorted((adj[u] & target) - used - {end}):
            if len(path) > 1:
                a = path[-2]
                if v not in adj[a] and not (
                    graph.endpoint(u, a) == ARROW and graph.endpoint(u, v) == ARROW
                ):
                    continue
            if not reachable(v, end, used):
                continue
            out.add(v)
            if out == target:
                return
            visit([*path, v], used | {v}, end)

    visit([x], {x}, y)
    if out != target:
        visit([y], {y}, x)
    return out


def removable_edges(stage1, tick=lambda: None):
    """Algorithm 3 lines 1--4; assumes a valid Algorithm 2 result."""
    g = stage1.global_graph
    observed = [set(h.nodes) for h in stage1.local_graphs]
    adj: dict[str, set[str]] = {v: set() for v in g.nodes}
    for x, y in g.edges():
        adj[x].add(y)
        adj[y].add(x)
    result = []
    for x, y in g.edges():
        tick()
        relevant = [v for v in observed if {x, y} <= v and (adj[x] <= v or adj[y] <= v)]
        if not relevant:
            result.append(key(x, y))
            continue
        if any(set(g.nodes) <= v for v in relevant):
            continue
        p = poss_sep(g, x, y, tick=tick) | {x, y}
        if all(not (p | adj[x]) <= v and not (p | adj[y]) <= v for v in relevant):
            result.append(key(x, y))
    return sorted(result)


def pag_key(g):
    return tuple(
        (x, y, int(g.endpoint(x, y)), int(g.endpoint(y, x)))
        for x, y in sorted(g.edges())
    )
