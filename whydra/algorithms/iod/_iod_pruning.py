"""Necessary constraints on unshielded triples and bitset enumeration.

No ground truth; no changes to CI decisions or the accepted MAG definition.
For each stored X _||_ Y | S and present X-B-Y, X,Y are nonadjacent.
The 2-edge path requires a collider at B if B is outside S, otherwise
requires a noncollider. This holds even when B is not observed at that site.
"""

from collections import defaultdict
from itertools import product


def separator_types(stage):
    out = defaultdict(set)
    for (_, pair), s in stage.sepsets.items():
        a, c = sorted(pair)
        for b in stage.global_graph.nodes:
            if b not in (a, c):
                out[(a, b, c)].add(b not in s)
    return out


def forced_triples(h, triples, fixed, poss, types):
    """Filter exact collider assignments allowed by the old search.

    Forced colliders must already be fixed or be in the old PossImm.
    Thus this optimization cannot introduce any new branch.
    """
    required = set(fixed)
    allowed = set(poss)
    for t in triples:
        v = types.get(t, set())
        if len(v) > 1:
            return None
        if v == {True}:
            if t not in fixed and t not in allowed:
                return None
            required.add(t)
            allowed.discard(t)
        elif v == {False}:
            if t in fixed:
                return None
            allowed.discard(t)
    return required, sorted(allowed)


def endpoint_collider_candidates(h, triples, required, poss, tick, stats):
    """Enumerate exact realizable subsets by middle-vertex arrowhead masks.

    A selected triple is determined by the two incident arrowheads; there
    are at most 2^degree masks rather than 2^choose(degree,2) triple subsets.
    Every output is checked for closure and no other triple may be a collider.
    """
    by = defaultdict(list)
    req = defaultdict(set)
    opt = defaultdict(set)
    for t in sorted(triples):
        by[t[1]].append(t)
    for t in required:
        req[t[1]].add(t)
    for t in poss:
        opt[t[1]].add(t)
    options = []
    for b, ts in by.items():
        r = req[b]
        o = opt[b]
        initial = (
            {v for v in h.neighbors(b) if h.endpoint(b, v) == 2}
            if hasattr(h, "neighbors")
            else {v for v in h.nodes if v != b and h.endpoint(b, v) == 2}
        )
        forced = initial | {v for a, _, c in r for v in (a, c)}
        if any(h.endpoint(b, v) == 1 for v in forced):
            return
        variable = sorted({v for a, _, c in o for v in (a, c)} - forced)
        if any(h.endpoint(b, v) == 1 for v in variable):
            raise ValueError("Tail in optional collider")
        seen = set()
        local = []
        for mask in range(1 << len(variable)):
            tick()
            stats["endpoint_masks"] += 1
            arrows = forced | {v for i, v in enumerate(variable) if mask >> i & 1}
            chosen = frozenset(t for t in ts if t[0] in arrows and t[2] in arrows)
            if not r <= chosen <= r | o or chosen in seen:
                continue
            # Extra arrows that participate in no selected triple must not be added.
            # Reconstruct the exact subset from initial arrows and chosen triples.
            closed = initial | {v for a, _, c in chosen for v in (a, c)}
            if frozenset(t for t in ts if t[0] in closed and t[2] in closed) != chosen:
                continue
            seen.add(chosen)
            local.append(chosen)
        if not local:
            return
        options.append(local)
    for choices in product(*options):
        tick()
        stats["collider_branches"] += 1
        yield set().union(*choices)


def forbidden_edge_sets(g, types):
    """Compute forbidden edge sets for conflicting local constraints.

    Uses only triples whose outer vertices have a recorded separator;
    their direct adjacency is already excluded from the initial graph.
    """
    es = {tuple(sorted(e)) for e in g.edges()}
    bad = set()
    arrows = defaultdict(list)
    non = []

    def e(a, b):
        return tuple(sorted((a, b)))

    for a, b in es:
        if g.endpoint(a, b) == 2:
            arrows[a, b].append(frozenset({e(a, b)}))
        if g.endpoint(b, a) == 2:
            arrows[b, a].append(frozenset({e(a, b)}))
    for (a, b, c), v in types.items():
        if e(a, b) not in es or e(b, c) not in es or e(a, c) in es:
            continue
        pair = frozenset((e(a, b), e(b, c)))
        if len(v) > 1:
            bad.add(pair)
            continue
        if v == {True}:
            if 1 in (g.endpoint(b, a), g.endpoint(b, c)):
                bad.add(pair)
                continue
            arrows[b, a].append(pair)
            arrows[b, c].append(pair)
        else:
            non.append((a, b, c, pair))
    for a, b, c, pair in non:
        for u in arrows[b, a]:
            for v in arrows[b, c]:
                bad.add(pair | u | v)
    minimal: list[frozenset[tuple[str, str]]] = []
    for x in sorted(bad, key=lambda s: (len(s), sorted(s))):
        if not any(y <= x for y in minimal):
            minimal.append(x)
    return minimal


def skeleton_bitsets(
    nodes, edges, optional, required, forbidden, tick, stats, sparse_first=False
):
    """Enumerate all subsets except monotone conflicts; use cheap bitsets.

    Does not prune on a quality score or ground truth. Connectivity checked
    at leaves by the caller, which also verifies every final MAG.
    """
    mandatory = edges - set(optional)
    idx = {e: i for i, e in enumerate(optional)}
    clauses = []
    for s in forbidden:
        m = sum(1 << idx[e] for e in s if e in idx)
        if not m:
            stats["pruned_skeleton_constraints"] += 1
            return
        clauses.append(m)
    # Clauses become violated only when their highest-index edge is kept.
    by: list[list[int]] = [[] for _ in optional]
    for m in set(clauses):
        by[m.bit_length() - 1].append(m)
    # Try keeping edges first, as in v0.3.4; no early stop after a witness.
    stack = [(0, 0)]
    while stack:
        i, mask = stack.pop()
        tick()
        if i == len(optional):
            stats["skeletons"] += 1
            yield mandatory | {e for j, e in enumerate(optional) if mask >> j & 1}
            continue
        if not sparse_first:
            stack.append((i + 1, mask))
        keep = mask | (1 << i)
        if any(keep & m == m for m in by[i]):
            stats["pruned_skeleton_constraints"] += 1
            stats["skipped_constraint_skeletons"] += 1 << (len(optional) - i - 1)
        else:
            stack.append((i + 1, keep))
        if sparse_first:
            stack.append((i + 1, mask))


class SearchGraph:
    """Fixed-skeleton internal representation.

    Orientations are mutable. Adjacency is cached and shared across copies. Never exposed as the public PAG type.
    """

    def __init__(self, nodes, edges, source):
        self.nodes = tuple(nodes)
        self._edges = tuple(sorted(edges))
        self._marks: dict[tuple[str, str], int] = {}
        adj: dict[str, list[str]] = {v: [] for v in nodes}
        for a, b in self._edges:
            adj[a].append(b)
            adj[b].append(a)
            self._marks[a, b] = int(source.endpoint(a, b))
            self._marks[b, a] = int(source.endpoint(b, a))
        self._neighbors = {v: tuple(sorted(w)) for v, w in adj.items()}

    def endpoint(self, a, b):
        return self._marks.get((a, b), 0)

    def adjacent(self, a, b):
        return (a, b) in self._marks

    def neighbors(self, a):
        return self._neighbors[a]

    def edges(self):
        return self._edges

    def set_endpoint(self, a, b, m):
        self._marks[a, b] = int(m)

    def copy(self):
        g = object.__new__(SearchGraph)
        g.nodes = self.nodes
        g._edges = self._edges
        g._neighbors = self._neighbors
        g._marks = self._marks.copy()
        return g

    def public(self, graph_cls):
        g = graph_cls(self.nodes)
        for a, b in self._edges:
            g.add_edge(a, b, self._marks[a, b], self._marks[b, a])
        return g


def possible_ip_feasible(h, triples, selected, constraints, tick=lambda: None):
    """Necessary feasibility test for an exact unshielded-collider assignment.

    May accept impossible branches; cannot reject a valid MAG completion.
    Noncollider tails are propagated only in this temporary graph. Possible
    ancestry and possible inducing walks deliberately overapproximate paths.
    """
    noncolliders = triples - selected
    q = h.copy()
    for a, b, c in noncolliders:
        x, y = q.endpoint(b, a), q.endpoint(b, c)
        if x == y == 2:
            return False
        if x == 2 and y == 3:
            q.set_endpoint(b, c, 1)
        elif y == 2 and x == 3:
            q.set_endpoint(b, a, 1)
    # Directed ancestor relation for definite edges, and an upper bound for
    # possible directed paths. Both relations are reflexive.
    nodes = q.nodes
    idx = {v: i for i, v in enumerate(nodes)}
    definite = {v: 1 << idx[v] for v in nodes}
    possible = definite.copy()
    for a, b in q.edges():
        for x, y in ((a, b), (b, a)):
            u, v = q.endpoint(x, y), q.endpoint(y, x)
            if u == 1 and v == 2:
                definite[y] |= 1 << idx[x]
            if u != 2 and v != 1:
                possible[y] |= 1 << idx[x]
    for k in nodes:
        kb = 1 << idx[k]
        for v in nodes:
            if definite[v] & kb:
                definite[v] |= definite[k]
            if possible[v] & kb:
                possible[v] |= possible[k]
    for a, b in q.edges():
        if q.endpoint(a, b) == 2 and definite[b] >> idx[a] & 1:
            return False
        if q.endpoint(b, a) == 2 and definite[a] >> idx[b] & 1:
            return False
        if q.endpoint(a, b) == q.endpoint(b, a) == 1 and any(
            q.endpoint(v, w) == 2 for v in (a, b) for w in q.neighbors(v)
        ):
            return False
    for (a, b), obs in constraints:
        if q.adjacent(a, b):
            continue
        tick()
        latent = set(nodes) - set(obs)
        if not latent:
            return False
        may_ancestor = possible[a] | possible[b]
        # An actual inducing path must contain a latent noncollider, or
        # maximality would imply a direct edge. Track this fact in the state.
        todo = [(a, v, False) for v in q.neighbors(a) if v != b]
        seen = set(todo)
        ok = False
        while todo:
            u, v, has_latent = todo.pop()
            for w in q.neighbors(v):
                if w in (u, a):
                    continue
                t = (min(u, w), v, max(u, w))
                x, y = q.endpoint(v, u), q.endpoint(v, w)
                nc = v in latent and not (x == y == 2)
                col = (
                    bool(may_ancestor >> idx[v] & 1)
                    and x != 1
                    and y != 1
                    and t not in noncolliders
                )
                for flag in (
                    {has_latent or nc}
                    if nc and not col
                    else {has_latent}
                    if col and not nc
                    else {has_latent, True}
                    if nc and col
                    else set()
                ):
                    if w == b:
                        if flag:
                            ok = True
                            break
                        continue
                    state = (v, w, flag)
                    if state not in seen:
                        seen.add(state)
                        todo.append(state)
                if ok:
                    break
            if ok:
                break
        if not ok:
            return False
    return True
