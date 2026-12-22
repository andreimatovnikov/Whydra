"""Experimental Algorithm 3, Tillman & Spirtes (2011), with Zhang (2007) R1-R10.

Compatible with the MixedGraph interface in the Colab notebook. Small graphs only.
Source: https://proceedings.mlr.press/v15/tillman11a/tillman11a.pdf, Algorithm 3.
No claim of general correctness of this implementation or upstream Algorithm 2.
"""

from collections import Counter
from itertools import combinations, pairwise, product
from time import perf_counter
from typing import Any

from ._iod_pruning import (
    SearchGraph,
    endpoint_collider_candidates,
    forbidden_edge_sets,
    forced_triples,
    possible_ip_feasible,
    separator_types,
    skeleton_bitsets,
)
from ._iod_reference import ARROW, CIRCLE, TAIL, MAGView, stage1_violations, violations
from ._iod_search import key, pag_key, removable_edges


class OrientationConflict(Exception):
    pass


def neighbors(g, x):
    return (
        g.neighbors(x)
        if isinstance(g, SearchGraph)
        else sorted(g.neighbors(x))
        if hasattr(g, "neighbors")
        else sorted(v for v in g.nodes if v != x and g.endpoint(x, v))
    )


def marks(g, a, b):
    return int(g.endpoint(a, b)), int(g.endpoint(b, a))


def adjacent(g, a, b):
    return bool(g.endpoint(a, b))


def direct(g, a, b):
    return marks(g, a, b) == (TAIL, ARROW)


def collider(g, a, b, c):
    return g.endpoint(b, a) == g.endpoint(b, c) == ARROW


def unshielded(g):
    return {
        (a, b, c)
        for b in g.nodes
        for a, c in combinations(neighbors(g, b), 2)
        if not adjacent(g, a, c)
    }


def possible_immoralities(g, stage1):
    """Algorithm 3 lines 8-11. Return unshielded possible colliders not fixed by local sepsets."""
    out = []
    for a, b, c in sorted(unshielded(g)):
        if collider(g, a, b, c):
            continue
        if TAIL in (g.endpoint(b, a), g.endpoint(b, c)):
            continue
        if any(
            b in h.nodes and (i, key(a, c)) in stage1.sepsets
            for i, h in enumerate(stage1.local_graphs)
        ):
            continue
        out.append((a, b, c))
    return out


def orient(g, changes):
    """Atomic monotone orientation. Never overwrite an invariant mark."""
    for a, b, m in changes:
        if g.endpoint(a, b) not in (CIRCLE, m):
            raise OrientationConflict((a, b, m))
    changed = False
    for a, b, m in changes:
        if g.endpoint(a, b) == CIRCLE:
            g.set_endpoint(a, b, m)
            changed = True
    return changed


def paths(g, a, b, predicate=lambda a, b: True, uncovered=False, tick=lambda: None):
    def walk(p):
        tick()
        if p[-1] == b:
            yield tuple(p)
            return
        for v in neighbors(g, p[-1]):
            if v in p or not predicate(p[-1], v):
                continue
            if uncovered and len(p) > 1 and adjacent(g, p[-2], v):
                continue
            yield from walk([*p, v])

    yield from walk([a])


def discriminating_paths(g, tick=lambda: None):
    """Paths <theta,...,a,b,c>; all internal vertices before b are colliders and parents of c."""
    for c in g.nodes:
        for b in neighbors(g, c):
            if g.endpoint(b, c) != CIRCLE:
                continue
            for a in neighbors(g, b):
                if a == c or not direct(g, a, c) or g.endpoint(a, b) != ARROW:
                    continue

                def extend(p, *, c=c):
                    tick()
                    v = p[0]
                    for u in neighbors(g, v):
                        if u in p or g.endpoint(v, u) != ARROW:
                            continue
                        q = (u, *p)
                        if not adjacent(g, u, c):
                            yield q
                        elif direct(g, u, c) and g.endpoint(u, v) == ARROW:
                            yield from extend(q)

                yield from extend((a, b, c))


def rule_step(g, tick=lambda: None):
    """Return one applicable deterministic rule and its endpoint changes (R4 separate)."""
    for b in g.nodes:
        for a, c in product(neighbors(g, b), repeat=2):
            if a == c:
                continue
            if (
                g.endpoint(b, a) == ARROW
                and g.endpoint(b, c) == CIRCLE
                and not adjacent(g, a, c)
            ):
                return "R1", [(b, c, TAIL), (c, b, ARROW)]
            if (
                g.endpoint(c, a) == CIRCLE
                and g.endpoint(b, a) == ARROW
                and g.endpoint(c, b) == ARROW
                and (direct(g, a, b) or direct(g, b, c))
            ):
                return "R2", [(c, a, ARROW)]
            if not adjacent(g, a, c) and collider(g, a, b, c):
                for d in neighbors(g, b):
                    if (
                        d not in (a, c)
                        and g.endpoint(b, d)
                        == g.endpoint(d, a)
                        == g.endpoint(d, c)
                        == CIRCLE
                    ):
                        return "R3", [(b, d, ARROW)]
    for a, b in g.edges():
        if marks(g, a, b) == (CIRCLE, CIRCLE):
            for p in paths(
                g, a, b, lambda x, y: marks(g, x, y) == (CIRCLE, CIRCLE), True, tick
            ):
                if (
                    len(p) >= 4
                    and not adjacent(g, a, p[-2])
                    and not adjacent(g, b, p[1])
                ):
                    return "R5", [
                        (x, y, TAIL)
                        for u, v in [(a, b), *pairwise(p)]
                        for x, y in [(u, v), (v, u)]
                    ]
    for b in g.nodes:
        for a, c in product(neighbors(g, b), repeat=2):
            if a == c or g.endpoint(b, c) != CIRCLE:
                continue
            if marks(g, a, b) == (TAIL, TAIL):
                return "R6", [(b, c, TAIL)]
            if marks(g, a, b) == (TAIL, CIRCLE) and not adjacent(g, a, c):
                return "R7", [(b, c, TAIL)]

    def pd(a, b):
        return g.endpoint(a, b) != ARROW and g.endpoint(b, a) != TAIL

    for u, v in g.edges():
        for a, c in [(u, v), (v, u)]:
            if marks(g, a, c) != (CIRCLE, ARROW):
                continue
            for b in neighbors(g, a):
                if (
                    b != c
                    and marks(g, a, b) in ((TAIL, ARROW), (TAIL, CIRCLE))
                    and direct(g, b, c)
                ):
                    return "R8", [(a, c, TAIL)]
            for p in paths(g, a, c, pd, True, tick):
                if len(p) >= 4 and not adjacent(g, p[1], c):
                    return "R9", [(a, c, TAIL)]
            parents = [b for b in neighbors(g, c) if b != a and direct(g, b, c)]
            first = {
                b: {p[1] for p in paths(g, a, b, pd, True, tick) if len(p) > 1}
                for b in parents
            }
            for b, d in combinations(parents, 2):
                if any(
                    x != y and not adjacent(g, x, y) for x in first[b] for y in first[d]
                ):
                    return "R10", [(a, c, TAIL)]
    return None


def orientation_branches(g, stats=None, tick=lambda: None):
    """Close deterministic rules and branch on R4 rather than using a global Sepset."""
    if stats is None:
        stats = Counter()
    seen = set()

    def visit(h):
        tick()
        try:
            while (step := rule_step(h, tick)) is not None:
                rule, changes = step
                if not orient(h, changes):
                    raise RuntimeError("No progress")
                stats[rule] += 1
        except OrientationConflict:
            stats["orientation_conflicts"] += 1
            return
        sig = pag_key(h)
        if sig in seen:
            return
        seen.add(sig)
        p = next(discriminating_paths(h, tick), None)
        if p is None:
            yield h
            return
        a, b, c = p[-3:]
        stats["R4"] += 1
        for changes in [
            [(b, c, TAIL), (c, b, ARROW)],
            [(a, b, ARROW), (b, a, ARROW), (b, c, ARROW), (c, b, ARROW)],
        ]:
            k = h.copy()
            try:
                orient(k, changes)
            except OrientationConflict:
                stats["orientation_conflicts"] += 1
                continue
            yield from visit(k)

    yield from visit(g.copy())


def mag_representative(pag):
    """Construct a MAG using Zhang (2007), Lemma 4, then simplicial elimination.

    Correction to literal Algorithm 3 line 18 (Tillman & Spirtes 2011):
    use a directed completion for tail-circle edges. Blindly using tails means a
    circle-circle component may introduce an arrowhead into an undirected edge.
    See the six-node selection-MAG regression in test_iod_paper_audit.py.
    """
    g = pag.copy()
    circle: dict[str, set[str]] = {v: set() for v in g.nodes}
    for a, b in g.edges():
        x, y = marks(g, a, b)
        if x == y == CIRCLE:
            circle[a].add(b)
            circle[b].add(a)
        elif x == CIRCLE:
            g.set_endpoint(a, b, ARROW if y == TAIL else TAIL)
        elif y == CIRCLE:
            g.set_endpoint(b, a, ARROW if x == TAIL else TAIL)
    while circle:
        v = next(
            (
                v
                for v in sorted(circle)
                if all(b in circle[a] for a, b in combinations(circle[v], 2))
            ),
            None,
        )
        if v is None:
            return None
        for u in circle[v]:
            g.set_endpoint(u, v, TAIL)
            g.set_endpoint(v, u, ARROW)
            circle[u].remove(v)
        del circle[v]
    return g


def _connected_requirements(nodes, edges, required):
    """Necessary condition for every inducing path: endpoints connected."""
    if not required:
        return True
    parent = {v: v for v in nodes}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for a, b in edges:
        parent[find(a)] = find(b)
    return all(find(a) == find(b) for a, b in required)


def skeleton_candidates(
    nodes, edges, optional, required, tick, stats, prune, sparse_first=False
):
    if not prune or not optional or not required:
        for mask in product(
            (True, False) if sparse_first else (False, True), repeat=len(optional)
        ):
            tick()
            stats["skeletons"] += 1
            yield edges - {p for p, flag in zip(optional, mask, strict=False) if flag}
        return
    # A prefix keeps every undecided edge. Removing more edges cannot
    # reconnect disconnected endpoints. Never prune on a heuristic score.
    stack = [(0, edges)]
    while stack:
        i, present = stack.pop()
        tick()
        if not _connected_requirements(nodes, present, required):
            stats["pruned_skeleton_prefixes"] += 1
            stats["skipped_skeletons"] += 1 << (len(optional) - i)
            continue
        if i == len(optional):
            stats["skeletons"] += 1
            yield present
            continue
        children = [(i + 1, present - {optional[i]}), (i + 1, present)]
        stack.extend(reversed(children) if sparse_first else children)


def collider_candidates(h, triples, fixed, poss, tick, stats, prune):
    if not prune or len(poss) <= 2:
        for flags in product((False, True), repeat=len(poss)):
            tick()
            stats["collider_branches"] += 1
            yield fixed | {t for t, flag in zip(poss, flags, strict=False) if flag}
        return
    # Encode arrowheads as bits. Orienting a selected collider can force
    # other unshielded colliders. A forbidden/previously excluded collider
    # cannot become unforced because endpoint orientation is monotone.
    endpoints = {
        e: i for i, e in enumerate((a, b) for a in h.nodes for b in neighbors(h, a))
    }

    def mask(t):
        a, b, c = t
        return (1 << endpoints[b, a]) | (1 << endpoints[b, c])

    initial = sum(
        1 << i for (a, b), i in endpoints.items() if h.endpoint(a, b) == ARROW
    )
    forbidden = tuple(mask(t) for t in triples - fixed - set(poss))
    masks = [mask(t) for t in poss]
    stack: list[tuple[int, int, tuple[int, ...], frozenset[tuple[str, str, str]]]] = [
        (0, initial, forbidden, frozenset())
    ]
    while stack:
        i, arrows, excluded, chosen = stack.pop()
        tick()
        if any(arrows & m == m for m in excluded):
            stats["pruned_collider_prefixes"] += 1
            stats["skipped_collider_assignments"] += 1 << (len(poss) - i)
            continue
        if i == len(poss):
            stats["collider_branches"] += 1
            yield fixed | set(chosen)
            continue
        m = masks[i]
        stack.append((i + 1, arrows | m, excluded, chosen | {poss[i]}))
        stack.append((i + 1, arrows, (*excluded, m), chosen))


class _SearchTimeout(TimeoutError):
    search_diagnostics: dict[str, object]
    partial_pags: list
    partial_representatives: list


def iod_algorithm3(
    stage1,
    graph_cls,
    *,
    max_nodes=8,
    max_states=1_000_000,
    timeout_seconds=120,
    facts=None,
    use_remedges=True,
    prune=True,
    constraint_prune=True,
    first_only=False,
):
    """Direct PAG search; supports selection effects (as in the paper).

    Optional facts adds a stronger validation criterion, not part of Algorithm 3.
    Counts search work, not the number of MAGs in a class. Raises on budget exhaustion.
    """
    start = perf_counter()
    g0 = stage1.global_graph
    stats: Counter[str] = Counter()
    out: dict[tuple, tuple[Any, Any]] = {}
    if len(g0.nodes) > max_nodes:
        raise ValueError("Small graph limit exceeded")
    if max_states < 1 or timeout_seconds <= 0:
        raise ValueError("Invalid budget")

    def tick():
        stats["states"] += 1
        if stats["states"] > max_states or perf_counter() - start > timeout_seconds:
            exc = _SearchTimeout(
                "Algorithm 3 search budget exceeded; no complete result"
            )
            exc.search_diagnostics = dict(
                stats,
                partial_pags_found=len(out),
                complete=False,
                search_seconds=perf_counter() - start,
            )
            exc.partial_pags = [v[0] for _, v in sorted(out.items())]
            exc.partial_representatives = [v[1] for _, v in sorted(out.items())]
            raise exc

    edges = {key(a, b) for a, b in g0.edges()}
    rem = set(removable_edges(stage1, tick=tick)) if use_remedges else edges
    optional = sorted(edges & rem)
    required = {tuple(pair) for pair, obs in stage1.inducing_constraints}
    types = separator_types(stage1) if prune and constraint_prune else {}
    enhanced = prune and constraint_prune
    # A monotone constraint prefix removes only skeletons with no possible orientation.
    forbidden = forbidden_edge_sets(g0, types) if enhanced else []
    stats["forbidden_skeleton_clauses"] = len(forbidden)
    skeletons = (
        skeleton_bitsets(
            g0.nodes,
            edges,
            optional,
            required,
            forbidden,
            tick,
            stats,
            sparse_first=first_only,
        )
        if forbidden
        else skeleton_candidates(
            g0.nodes,
            edges,
            optional,
            required,
            tick,
            stats,
            prune,
            sparse_first=first_only,
        )
    )
    for present in skeletons:
        if enhanced:
            h = SearchGraph(g0.nodes, present, g0)
        else:
            h = graph_cls(g0.nodes)
            for a, b in sorted(present):
                h.add_edge(a, b, *marks(g0, a, b))
        # Compute connected components once per skeleton.
        components = {}
        for root in h.nodes:
            if root in components:
                continue
            components[root] = root
            todo = [root]
            while todo:
                u = todo.pop()
                for v in neighbors(h, u):
                    if v not in components:
                        components[v] = root
                        todo.append(v)
        if any(
            components[a] != components[b]
            for (a, b), obs in stage1.inducing_constraints
        ):
            stats["disconnected_skeletons"] += 1
            continue
        triples = unshielded(h)
        fixed = {t for t in triples if collider(h, *t)}
        poss = possible_immoralities(h, stage1)
        if enhanced:
            forced = forced_triples(h, triples, fixed, poss, types)
            if forced is None:
                stats["incompatible_triples"] += 1
                continue
            fixed, poss = forced
            selections = endpoint_collider_candidates(
                h, triples, fixed, poss, tick, stats
            )
        else:
            selections = collider_candidates(
                h, triples, fixed, poss, tick, stats, prune
            )
        for selected in selections:
            k = h.copy()
            try:
                for a, b, c in sorted(selected):
                    orient(k, [(b, a, ARROW), (b, c, ARROW)])
            except OrientationConflict:
                continue
            # A selected subset is an exact assignment, not just required colliders.
            if {t for t in triples if collider(k, *t)} != selected:
                continue
            if enhanced and not possible_ip_feasible(
                k, triples, selected, stage1.inducing_constraints, tick
            ):
                stats["pruned_possible_ip"] += 1
                continue
            for j in orientation_branches(k, stats, tick):
                tick()
                if {t for t in triples if collider(j, *t)} != selected:
                    continue
                rep = mag_representative(j)
                if rep is None or not MAGView(rep).is_mag():
                    stats["invalid_representatives"] += 1
                    continue
                if {t for t in triples if collider(rep, *t)} != selected:
                    continue
                if any(stage1_violations(rep, stage1).values()):
                    continue
                if facts is not None and violations(rep, facts):
                    continue
                out[pag_key(j)] = (
                    (j.public(graph_cls), rep.public(graph_cls))
                    if enhanced
                    else (j, rep)
                )
                if first_only:
                    a, b = out[pag_key(j)]
                    return dict(
                        pags=[a],
                        representatives=[b],
                        n_pags=1,
                        complete=False,
                        fit_seconds=perf_counter() - start,
                        **stats,
                    )
    values = [out[k] for k in sorted(out)]
    return dict(
        pags=[v[0] for v in values],
        representatives=[v[1] for v in values],
        n_pags=len(values),
        complete=True,
        fit_seconds=perf_counter() - start,
        **stats,
    )
