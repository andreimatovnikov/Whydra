"""Independent exhaustive 4-node MAG audit (five fixed observation layouts)."""

from itertools import combinations, pairwise, permutations, product
from types import SimpleNamespace

from whydra.algorithms.iod._iod import CIStatus

V = "ABCD"
P = list(combinations(range(4), 2))
Q = [(a, b, z) for a, b in P for z in range(16) if not z & ((1 << a) | (1 << b))]
QUERY_INDEX = {q: i for i, q in enumerate(Q)}
paths = {
    (a, b): [
        (a, *p, b)
        for k in range(3)
        for p in permutations([i for i in range(4) if i not in (a, b)], k)
    ]
    for a, b in P
}


def census():
    groups = {}
    count = 0
    for marks in product(((0, 0), (1, 2), (2, 1), (2, 2), (1, 1)), repeat=6):
        m = [[0] * 4 for _ in V]
        r = [1 << i for i in range(4)]
        for (a, b), (u, v) in zip(P, marks, strict=False):
            m[a][b] = u
            m[b][a] = v
            if (u, v) == (1, 2):
                r[a] |= 1 << b
            if (u, v) == (2, 1):
                r[b] |= 1 << a
        for k in range(4):
            for i in range(4):
                if r[i] >> k & 1:
                    r[i] |= r[k]
        if any(
            (m[a][b] == 2 and r[a] >> b & 1)
            or (m[b][a] == 2 and r[b] >> a & 1)
            or (m[a][b] == m[b][a] == 1 and (2 in m[a] or 2 in m[b]))
            for a, b in P
        ):
            continue
        sig = 0
        for i, (a, b, z) in enumerate(Q):
            if not any(
                all(m[u][v] for u, v in pairwise(p))
                and all(
                    (
                        bool(r[v] & z)
                        if m[v][u] == m[v][w] == 2
                        else not bool(z >> v & 1)
                    )
                    for u, v, w in zip(p, p[1:], p[2:], strict=False)
                )
                for p in paths[a, b]
            ):
                sig |= 1 << i
        if any(
            not m[a][b]
            and not any(
                sig >> QUERY_INDEX[a, b, z] & 1 for aa, bb, z in Q if (aa, bb) == (a, b)
            )
            for a, b in P
        ):
            continue
        count += 1
        if sig not in groups:
            groups[sig] = list(marks)
        else:
            groups[sig] = [
                tuple(a if a == b else 3 for a, b in zip(u, v, strict=False))
                for u, v in zip(groups[sig], marks, strict=False)
            ]
    return groups, count


def as_key(m):
    return tuple((V[a], V[b], u, v) for (a, b), (u, v) in zip(P, m, strict=False) if u)


class IndependentCI:
    def __init__(self, data, sig):
        self.data = data
        self.sig = sig

    def test(self, x, y, z=()):
        a, b = sorted((V.index(x), V.index(y)))
        mask = sum(1 << V.index(v) for v in z)
        return SimpleNamespace(
            status=CIStatus.UNKNOWN
            if not self.data.is_testable(x, y, z)
            else CIStatus.INDEPENDENT
            if self.sig >> QUERY_INDEX[a, b, mask] & 1
            else CIStatus.DEPENDENT,
            p_value=None,
        )
