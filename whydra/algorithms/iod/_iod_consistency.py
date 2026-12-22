"""Sound sufficient inconsistency certificates for Algorithm 2's Sepset/IP.

No ground truth, no relaxation; failure to find a certificate means UNKNOWN.
Uses marginal MAG existence and m-separation, including selection graphs.
"""

from collections import defaultdict
from itertools import combinations
from time import perf_counter


def certificates(
    stage,
    *,
    max_path_edges=5,
    max_steps=200_000,
    timeout_seconds=2.0,
    max_certificates=30,
):
    start = perf_counter()
    steps = 0
    out: list[dict[str, object]] = []
    limited = False

    def tick():
        nonlocal steps, limited
        steps += 1
        if (
            steps > max_steps
            or perf_counter() - start > timeout_seconds
            or len(out) >= max_certificates
        ):
            limited = True
            return False
        return True

    def emit(kind, **kwargs):
        if len(out) < max_certificates:
            out.append(dict(kind=kind, **kwargs))

    seps = [
        (i, tuple(sorted(pair)), frozenset(s)) for (i, pair), s in stage.sepsets.items()
    ]
    ips = [
        (tuple(sorted(pair)), frozenset(obs))
        for pair, obs in stage.inducing_constraints
    ]
    for i, local in enumerate(stage.local_graphs):
        if not tick():
            break
        obs = set(local.nodes)
        # Every IP on a superset of obs with endpoints in obs implies adjacency in obs.
        adj: dict[str, set[str]] = {v: set() for v in obs}
        for (a, b), scope in ips:
            if {a, b} <= obs <= scope:
                adj[a].add(b)
                adj[b].add(a)
        bypair = defaultdict(list)
        for j, (a, b), s in seps:
            if not {a, b, *s} <= obs:
                continue
            bypair[a, b].append((j, s))
            if b in adj[a]:
                emit(
                    "adjacency_vs_sepset",
                    dataset=i,
                    source_dataset=j,
                    pair=(a, b),
                    separator=sorted(s),
                )
        # In a projected MAG, an unshielded triple with nonadjacent endpoints
        # must be collider iff its middle is absent from EVERY separator.
        # Here nonadjacency follows from an available separator, not absence of IP.
        types = {}
        arrows: set[tuple[str, str]] = set()
        tails = set()
        noncolliders = []
        for b in sorted(obs):
            for a, c in combinations(sorted(adj[b]), 2):
                records = bypair.get((a, c), [])
                if not records:
                    continue
                choices = {b not in s for j, s in records}
                if len(choices) > 1:
                    emit(
                        "opposite_triple_status",
                        dataset=i,
                        triple=(a, b, c),
                        separators=[(j, sorted(s)) for j, s in records],
                    )
                    continue
                col = choices.pop()
                types[a, b, c] = types[c, b, a] = col
                if col:
                    arrows.update(((b, a), (b, c)))
                else:
                    noncolliders.append((a, b, c))
        # An arrow on one side of a definite noncollider forces a tail on the other.
        for a, b, c in noncolliders:
            if (b, a) in arrows:
                tails.add((b, c))
            if (b, c) in arrows:
                tails.add((b, a))
        for b, a in sorted(arrows & tails):
            emit("endpoint_conflict", dataset=i, endpoint=(b, a))
        # A known m-active path contradicts its stated separator. Colliders are
        # required to be in S (sufficient, not necessary); noncolliders outside S.
        for (a, b), records in sorted(bypair.items()):
            if limited:
                break
            for j, s in records:

                def walk(
                    path, *, b=b, adj=adj, types=types, tails=tails, arrows=arrows, s=s
                ):
                    if not tick():
                        return None
                    u = path[-1]
                    if u == b:
                        return path
                    if len(path) - 1 >= max_path_edges:
                        return None
                    for v in sorted(adj[u] - set(path)):
                        if len(path) > 1:
                            t = path[-2]
                            col = types.get((t, u, v))
                            if col is None:
                                if (u, t) in tails or (u, v) in tails:
                                    col = False
                                elif (u, t) in arrows and (u, v) in arrows:
                                    col = True
                            if col is None or col != (u in s):
                                continue
                        r = walk([*path, v])
                        if r is not None:
                            return r
                        if limited:
                            return None
                    return None

                if a == b:
                    continue
                p = walk([a])
                if p:
                    emit(
                        "forced_active_path",
                        dataset=i,
                        source_dataset=j,
                        pair=(a, b),
                        separator=sorted(s),
                        path=p,
                    )
                if limited:
                    break
    return {
        "status": "inconsistent" if out else "unknown",
        "certificates": out,
        "steps": steps,
        "limited": limited,
        "seconds": perf_counter() - start,
    }


def local_mag_feasibility(stage, *, max_states=100_000, timeout_seconds=3.0):
    """Independent bounded orientation search on each fixed marginal skeleton.

    If any projection is impossible, the global Sepset/IP system is impossible.
    A feasible projection for every dataset does NOT prove global feasibility.
    NetworkX paths and ancestry, no IOD MAG/m-separation predicates.
    """
    import networkx as nx

    start = perf_counter()
    states = 0
    rows = []
    if max_states < 1 or timeout_seconds <= 0:
        raise ValueError("Invalid budget")

    class Budget(Exception):
        pass

    def tick():
        nonlocal states
        states += 1
        if states > max_states or perf_counter() - start > timeout_seconds:
            raise Budget

    all_seps = [(tuple(sorted(pair)), set(s)) for (_, pair), s in stage.sepsets.items()]
    for i, local in enumerate(stage.local_graphs):
        nodes = tuple(sorted(local.nodes))
        obs = set(nodes)
        edges = sorted(tuple(sorted(e)) for e in local.edges())
        es = set(edges)
        ip_pairs = {
            tuple(sorted(pair))
            for pair, scope in stage.inducing_constraints
            if set(scope) == obs
        }
        local_missing = {
            tuple(sorted(pair)) for (j, pair), s in stage.sepsets.items() if j == i
        }
        # Only use a fixed skeleton if both its positive and negative facts are explicit.
        if not es <= ip_pairs or set(combinations(nodes, 2)) - es != local_missing:
            rows.append({"dataset": i, "status": "unknown_skeleton"})
            continue
        seps = [(a, b, s) for (a, b), s in all_seps if {a, b, *s} <= obs]
        if any((a, b) in es for a, b, s in seps):
            rows.append({"dataset": i, "status": "infeasible", "states": 0})
            break
        bypair = defaultdict(list)
        for a, b, s in seps:
            bypair[a, b].append(s)
        skeleton = nx.Graph()
        skeleton.add_nodes_from(nodes)
        skeleton.add_edges_from(edges)
        triples = []
        arrows: set[tuple[str, str]] = set()
        tails = set()
        for b in nodes:
            for a, c in combinations(sorted(skeleton.neighbors(b)), 2):
                if (a, c) in es:
                    continue
                for s in bypair[a, c]:
                    col = b not in s
                    triples.append((a, b, c, col))
                    if col:
                        arrows.update(((b, a), (b, c)))
        for a, b, c, col in triples:
            if not col:
                if (b, a) in arrows:
                    tails.add((b, c))
                if (b, c) in arrows:
                    tails.add((b, a))

        def options(a, b, *, arrows=arrows, tails=tails):
            return [
                (x, y)
                for x, y in ((1, 1), (1, 2), (2, 1), (2, 2))
                if all(
                    (e not in arrows or m == 2) and (e not in tails or m == 1)
                    for e, m in (((a, b), x), ((b, a), y))
                )
            ]

        opts = {e: options(*e) for e in edges}
        edges.sort(key=lambda e: len(opts[e]))
        marks: dict[tuple[str, str], int] = {}

        def feasible_partial(
            *, marks=marks, triples=triples, nodes=nodes, es=es, skeleton=skeleton
        ):
            if any(
                not col and marks.get((b, a)) == marks.get((b, c)) == 2
                for a, b, c, col in triples
            ):
                return False
            directed = nx.DiGraph()
            directed.add_nodes_from(nodes)
            for a, b in es:
                if (a, b) not in marks:
                    continue
                x, y = marks[a, b], marks[b, a]
                if (x, y) == (1, 2):
                    directed.add_edge(a, b)
                elif (x, y) == (2, 1):
                    directed.add_edge(b, a)
                elif (x, y) == (1, 1) and any(
                    marks.get((v, w)) == 2
                    for v in (a, b)
                    for w in skeleton.neighbors(v)
                ):
                    return False
            if not nx.is_directed_acyclic_graph(directed):
                return False
            for a, b in es:
                if marks.get((a, b)) == 2 and nx.has_path(directed, a, b):
                    return False
                if marks.get((b, a)) == 2 and nx.has_path(directed, b, a):
                    return False
            return directed

        def visit(
            j, *, edges=edges, seps=seps, skeleton=skeleton, marks=marks, opts=opts
        ):
            tick()
            directed = feasible_partial()
            if directed is False:
                return False
            if j == len(edges):
                for a, b, s in seps:
                    anc = set(s)
                    for v in s:
                        anc.update(nx.ancestors(directed, v))
                    for path in nx.all_simple_paths(skeleton, a, b):
                        tick()
                        if all(
                            (
                                v in anc
                                if marks[v, u] == marks[v, w] == 2
                                else v not in s
                            )
                            for u, v, w in zip(path, path[1:], path[2:], strict=False)
                        ):
                            return False
                return True
            a, b = edges[j]
            for x, y in opts[a, b]:
                marks[a, b] = x
                marks[b, a] = y
                if visit(j + 1):
                    return True
            marks.pop((a, b), None)
            marks.pop((b, a), None)
            return False

        before = states
        try:
            ok = visit(0)
        except Budget:
            rows.append({"dataset": i, "status": "budget", "states": states - before})
            break
        rows.append(
            {
                "dataset": i,
                "status": "feasible" if ok else "infeasible",
                "states": states - before,
            }
        )
        if not ok:
            break
    return {
        "status": "inconsistent"
        if any(r["status"] == "infeasible" for r in rows)
        else "unknown",
        "projections": rows,
        "states": states,
        "seconds": perf_counter() - start,
    }
