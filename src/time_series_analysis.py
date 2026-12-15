"""Daily and weekly decomposition on a regular UTC grid."""

import pandas as pd
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import acf
from .config import OUT


def decompose(s: pd.Series, key: str) -> None:
    m = MSTL(
        s, periods=(24, 168), stl_kwargs={"trend_jump": 12, "low_pass_jump": 12}
    ).fit()
    pd.concat([m.trend, m.seasonal, m.resid], axis=1).to_parquet(
        OUT / f"{key}_mstl.parquet"
    )
    pd.DataFrame({"raw": acf(s, nlags=336), "resid": acf(m.resid, nlags=336)}).to_csv(
        OUT / f"{key}_acf.csv"
    )
