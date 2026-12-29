# Integrating overlapping datasets (IOD)

**Experimental.** Import `StandaloneIOD` from `whydra.algorithms.iod`. It has its own multi-sample interface. The single-graph registry and its defaults are unchanged.

## Usage

Supply independent samples from a common causal structure with overlapping named variables. Matching column names must have the same meaning across samples. Use unique, nonempty string labels, finite numeric values and enough observations for each conditional independence test. The default Fisher-Z test assumes independent Gaussian observations and nondegenerate partial correlations. Interpretation relies on causal Markov and faithfulness assumptions. A variable absent from a site is omitted from its columns.

```python
import numpy as np
import pandas as pd
from whydra.algorithms.iod import StandaloneIOD

samples = []
for seed, columns in zip((1, 2, 3), ("ABC", "BCD", "CDE"), strict=True):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=1000)
    b = 0.8 * a + rng.normal(size=1000)
    c = 0.9 * a + rng.normal(size=1000)
    d = 0.7 * b + 0.6 * c + rng.normal(size=1000)
    e = 0.8 * d + rng.normal(size=1000)
    samples.append(pd.DataFrame(dict(A=a, B=b, C=c, D=d, E=e))[list(columns)])

model = StandaloneIOD(alpha=0.05)
graphs = model.run(samples)
print(model.status_, len(graphs))  # ok 28

# One expected candidate, in A, B, C, D, E order.
expected = np.array(
    [
        [0, 1, -1, 0, -1],
        [-1, 0, 0, 0, 0],
        [1, 0, 0, 2, 0],
        [0, 0, 2, 0, 2],
        [1, 0, 0, 2, 0],
    ]
)
assert any(np.array_equal(g.graph, expected) for g in graphs)
```

The model combines eligible local p-values with Fisher's method. It returns a list of Whydra GeneralGraph objects marked `pag`. Each partial ancestral graph represents an equivalence class. Circle endpoints denote uncertainty. Candidate order carries no quality ranking. The result can be sensitive to alpha, sample size and overlap.

## Reading the result

- `ok` means the search returned a complete nonempty set under the implemented constraints.
- `empty` returns an empty list. With consistency checks enabled, inspect `diagnostics_.get("empty_reason")`. Only a certificate establishes an explicit conflict.
- A search budget interruption raises `TimeoutError`. The status is `timeout` with no candidate or `partial_pag` if some were saved. In either case `graphs_` stays empty. Access `partial_graphs_` explicitly to convert saved candidates. This may require substantial memory.
- Invalid input raises an exception. A failed fit clears previous output and sets `status_` to `error` for non-timeout errors.

Defaults are eight variables, one million search states, a cooperative 120-second global search limit, and one worker. Override `max_nodes`, `max_states` and `timeout_seconds` with care. Local CI testing and consistency checks are outside that time limit. Enumeration can grow rapidly, including on small graphs. No additional runtime dependencies are required.

## Evidence and origin

Adapted from the project's standalone IOD v0.3.6 Python handoff (see `docs/CODE_PROVENANCE.md`). The method follows [Tillman and Spirtes (2011), Algorithms 2 and 3](https://proceedings.mlr.press/v15/tillman11a/tillman11a.pdf).

Run `python -m pytest -q tests/iod/test_public_example_v035.py`. For the Bang and Didelez four-variable example, the observed sets are ABC and BCD. The only observed independence is B independent of C given A. Independent enumeration of four-node MAGs gives eight PAGs. The test compares the exact endpoint sets with pruning enabled and disabled. This fixture does not establish general correctness or reproduce the 2011 benchmark.

## Choosing a profile

`StandaloneIOD()` defaults to `profile="paper_2011"`. It uses Fisher-Z,
combines p-values with Fisher’s method, removes edges sequentially in sorted
variable order, and runs PossSep and RemEdges without optional pruning.
Algorithm 3 line 18 first replaces a lone circle by a tail. If that
representative fails validation, the search tries directed completion of
tail-circle edges before discarding the candidate. Every accepted representative
passes the same MAG, collider and local constraint checks. The fallback is
recorded as `alternative_completions` in `diagnostics_` when used. It is an
explicit departure from the literal pseudocode, not a proof of completeness.

For stable edge deletion and pruning, use the optimized profile. It completes
tail-circle edges as directed edges. Results can differ. The consistency
check is optional in this profile.

```python
optimized = StandaloneIOD(profile="optimized", check_consistency=True)
print(len(optimized.run(samples)))  # 28
```

Users of the earlier draft can select `optimized` to retain its old default
search. Both profiles combine p-values across sites and return every accepted
candidate. Use Whydra’s PAG metrics on each candidate. The paper profile
specifies algorithm choices only. It does not reproduce the study’s seeds
or benchmark results.
