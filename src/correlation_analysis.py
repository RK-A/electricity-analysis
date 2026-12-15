"""Paired circular moving-block bootstrap for level and rank correlations."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .config import COLS, OUT, L, T, P, H, W, R
from .regression_analysis import design

PAIRS = [(T, L), (L, P), (W, P), (R, P), (H, L), (T, P)]


def correlations(d: pd.DataFrame, reps: int = 999) -> pd.DataFrame:
    a = d[COLS]
    for method in ["pearson", "spearman"]:
        a.corr(method).to_csv(OUT / f"{method}.csv")
    x = design(d).to_numpy()
    adjusted = (a - x @ np.linalg.lstsq(x, a.to_numpy(), rcond=None)[0]).corr()
    adjusted.to_csv(OUT / "adjusted.csv")
    cols = list(dict.fromkeys(z for pair in PAIRS for z in pair))
    values = a[cols].to_numpy()
    ix = tuple(np.array([[cols.index(z) for z in pair] for pair in PAIRS]).T)

    def measure(v: np.ndarray) -> np.ndarray:
        return np.stack([np.corrcoef(u.T)[ix] for u in (v, rankdata(v, axis=0))])

    rng = np.random.default_rng(42)
    n = len(d)
    obs = measure(values)
    boot = []
    for _ in range(reps):
        idx = (rng.integers(n, size=((n + 167) // 168, 1)) + np.arange(168)).ravel()[
            :n
        ] % n
        boot.append(measure(values[idx]))
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    p = (1 + (abs(boot - obs) >= abs(obs)).sum(axis=0)) / (reps + 1)
    res = pd.DataFrame(
        [
            dict(
                a=i,
                b=j,
                adjusted=adjusted.loc[i, j],
                r=obs[0, k],
                lo=lo[0, k],
                hi=hi[0, k],
                p=p[0, k],
                rho=obs[1, k],
                low=lo[1, k],
                high=hi[1, k],
                p_rank=p[1, k],
            )
            for k, (i, j) in enumerate(PAIRS)
        ]
    )
    res.to_csv(OUT / "pairs.csv", index=False)
    return res
