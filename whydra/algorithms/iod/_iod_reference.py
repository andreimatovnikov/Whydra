"""MAG validation, m-separation and inducing paths for IOD."""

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
