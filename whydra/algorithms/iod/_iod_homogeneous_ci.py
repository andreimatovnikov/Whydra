"""EXPERIMENTAL Algorithm 1 alternative, not original IOD.

Use only for independent iid rows from the SAME joint distribution, with
fixed observation masks. Pool eligible rows, never impute missing variables.
Whydra CIT or native Fisher Z is applied to each eligible pooled DataFrame.
The graph search and validation remain unchanged. No oracle used in fitting.
"""

import numpy as np
import pandas as pd

from ._iod import CIResult, CIStatus, PooledCITest, fisher_z_test


class HomogeneousPooledCI(PooledCITest):
    def __init__(self, data, alpha=0.05, local_test=fisher_z_test):
        super().__init__(data, alpha, local_test)
        self.pooled_frames = {}

    def test(self, x, y, z=()):
        x, y = sorted((x, y))
        z = tuple(sorted(set(z)))
        self.calls += 1
        if x == y or x in z or y in z or not {x, y, *z} <= self.data.variable_set:
            raise ValueError("Invalid CI query")
        k = (x, y, z)
        if k not in self.cache:
            ids = tuple(self.data.available_datasets(x, y, z))
            if not ids:
                r = CIResult(CIStatus.UNKNOWN, None, None, (), ())
            else:
                if len(ids) == 1:
                    df = self.data.datasets[ids[0]]
                else:
                    if ids not in self.pooled_frames:
                        common = sorted(
                            set.intersection(*(self.data.variable_sets[i] for i in ids))
                        )
                        self.pooled_frames[ids] = pd.concat(
                            [self.data.datasets[i][common] for i in ids],
                            ignore_index=True,
                        )
                    df = self.pooled_frames[ids]
                p = float(self.local_test(df, x, y, z))
                self.local_calls += 1
                if not np.isfinite(p) or not 0 <= p <= 1:
                    raise ValueError("Invalid p-value")
                r = CIResult(
                    CIStatus.INDEPENDENT if p > self.alpha else CIStatus.DEPENDENT,
                    p,
                    None,
                    ids,
                    (),
                )
            self.cache[k] = r
        return self.cache[k]
