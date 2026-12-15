"""Pre-specified family of three tests."""

import numpy as np
import pandas as pd
from scipy.stats import norm, chi2
from statsmodels.stats.multitest import multipletests
from .regression_analysis import WEATHER, hac
from .config import T


def tests(fits: dict, lag: int = 168) -> pd.DataFrame:
    rows = []
    for name, k in [("L2", "T2"), ("P1", "GW"), ("P2", WEATHER)]:
        m = fits[name]
        cov = hac(m, lag)
        b = m.params.loc[k]
        if name == "P2":
            stat = b @ np.linalg.solve(cov.loc[k, k], b)
            p = chi2.sf(stat, len(k))
            effect = m.rsquared - fits["P1"].rsquared
            # Delta method for the paired R-squared gain, including the SST denominator.
            y = m.model.endog
            z = (y - y.mean()) ** 2
            influence = (fits["P1"].resid ** 2 - m.resid**2 - effect * z) / z.mean()
            import statsmodels.api as sm

            se = np.sqrt(hac(sm.OLS(influence, np.ones(len(y))).fit(), lag).iloc[0, 0])
            lo, hi = effect - 1.959964 * se, effect + 1.959964 * se
        else:
            se = np.sqrt(cov.loc[k, k])
            stat = b / se
            p = 2 * norm.sf(abs(stat)) if k == "T2" else norm.sf(stat)
            effect, lo, hi = b, b - 1.959964 * se, b + 1.959964 * se
        rows.append(dict(model=name, stat=stat, p=p, effect=effect, lo=lo, hi=hi))
    df = pd.DataFrame(rows)
    if not np.isfinite(df.p).all():
        raise ValueError("Nonfinite test")
    df["reject"], df["holm"] = multipletests(df.p, method="holm")[:2]
    return df


def turning(fits: dict, d: pd.DataFrame) -> tuple:
    b = fits["L2"].params
    t = -b["T"] / (2 * b.T2) if b.T2 > 0 else np.nan
    return t, bool(d[T].min() < t < d[T].max())
