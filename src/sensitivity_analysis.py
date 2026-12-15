import pandas as pd
import statsmodels.api as sm
from .regression_analysis import models
from .hypothesis_testing import tests
from .config import OUT, P, L


def sensitivity(d: pd.DataFrame, fits: dict) -> pd.DataFrame:
    rows = {}

    def add(key: str, f: dict, lag: int) -> None:
        t = tests(f, lag)
        rows[key] = [*t.effect, *t.holm, f["P2"].params.W, int(f["P2"].nobs)]

    for lag in (168, 24, 336):
        add(f"HAC {lag}", fits, lag)
    for key, sub in [
        ("До", d[d.post == 0]),
        ("После", d[d.post == 1]),
        ("Центр", d[d[P].between(*d[P].quantile([0.01, 0.99]))]),
    ]:
        f = {
            name: sm.OLS(sub[L] / 1000 if name == "L2" else sub[P], x).fit()
            for name, x in models(sub).items()
            if name in ["L2", "P1", "P2"]
        }
        add(key, f, 168)
    s = pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=["T2", "GW", "delta", "p1", "p2", "p3", "wind", "n"],
    )
    s.to_csv(OUT / "sensitivity.csv")
    return s
