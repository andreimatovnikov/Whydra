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

model = StandaloneIOD(alpha=0.05, check_consistency=True)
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

Defaults are eight variables, one million search states, a cooperative 120-second global search limit, and one worker. Override `max_nodes`, `max_states` and `timeout_seconds` with care. Local CI testing and consistency checks are outside that time limit. Enumeration can grow rapidly, including on small graphs. The optional homogeneous pooling mode requires comparable distributions across sites. No additional runtime dependencies are required.

## Evidence and origin

Adapted from the project's standalone IOD v0.3.6 Python handoff. The method follows [Tillman and Spirtes (2011), Algorithms 2 and 3](https://proceedings.mlr.press/v15/tillman11a/tillman11a.pdf). The default skeleton search uses stable deletions. The small regression uses sequential deletions.

Run `python -m pytest -q tests/iod/test_public_example_v035.py`. For the Bang and Didelez four-variable example, the observed sets are ABC and BCD. The only observed independence is B independent of C given A. Independent enumeration of four-node MAGs gives eight PAGs. The test compares the exact endpoint sets with pruning enabled and disabled. This fixture does not establish general correctness or reproduce the 2011 benchmark.

## Replaying the 2011 pseudocode

Use the samples above to select the paper profile explicitly.

```python
paper = StandaloneIOD(profile="paper_2011", alpha=0.05)
candidates = paper.run(samples)
print(paper.diagnostics_["profile"], len(candidates))  # paper_2011 28
```

This profile uses Fisher-Z and Fisher's combination of eligible p-values
(Algorithm 1), sequential edge removal with sorted variable names and
PossSep refinement (Algorithm 2), and RemEdges with both optional pruning
passes disabled (Algorithm 3). The preliminary consistency check and extra
all-CI filter are off. Conflicting options raise ValueError.

For Algorithm 3 line 18 the profile replaces a lone circle by a tail when
constructing a representative. This can produce an invalid MAG, which the
final checks reject. The default profile instead completes tail-circle
edges as directed edges and uses stable skeleton deletion and pruning.
Results may differ. Both profiles retain deterministic traversal, checks
for impossible orientations and connectivity, and the same resource limits.
An interrupted run does not establish that the solution set is empty.

This option reproduces algorithm choices, not the paper's simulation
environment, seeds or benchmark results. For 14 variables, explicitly set
`max_nodes=14` and plan for a potentially expensive search.
