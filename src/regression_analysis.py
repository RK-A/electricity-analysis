"""Explanatory OLS and separate chronological evaluation."""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
from .config import L, P, T, H, W, R, OUT

WEATHER = ["T", "T2", "W", "R", "H"]


def design(d: pd.DataFrame) -> pd.DataFrame:
    """Weekend is already spanned by the weekday indicators."""
    x = pd.get_dummies(
        d[["hour", "day_of_week", "month"]].astype(str), drop_first=True, dtype=float
    )
    x["holiday"] = d.is_holiday.astype(float)
    if d.post.nunique() > 1:
        x["post"] = d.post
    return sm.add_constant(x)


def models(d: pd.DataFrame) -> dict:
    x = design(d)
    g = x.assign(GW=d[L] / 1000)
    t = x.assign(T=d[T])
    return dict(
        L0=x,
        L1=t,
        L2=t.assign(T2=d[T] ** 2),
        P0=x,
        P1=g,
        P2=g.assign(T=d[T], T2=d[T] ** 2, W=d[W], R=d[R] / 100, H=d[H]),
    )


def split(n: int) -> tuple:
    i, j = int(n * 0.7), int(n * 0.85)
    return slice(0, i), slice(i, j), slice(j, n)


def hac(fit, lag: int = 168) -> pd.DataFrame:
    """Bartlett HAC via overlapping sums with zero padding (exact triangular weights)."""
    x = fit.model.exog
    scores = x * fit.resid.to_numpy()[:, None]
    idx = fit.resid.index
    if isinstance(idx, pd.DatetimeIndex) and idx.freq is None:
        scores = pd.DataFrame(scores, index=idx).asfreq("h", fill_value=0).to_numpy()
    cum = np.pad(scores, ((lag + 1, lag), (0, 0))).cumsum(axis=0)
    windows = cum[lag + 1 :] - cum[: -lag - 1]
    bread = fit.normalized_cov_params
    return pd.DataFrame(
        (bread.to_numpy() @ (windows.T @ windows / (lag + 1)) @ bread.to_numpy()),
        index=bread.index,
        columns=bread.columns,
    )


def evaluate(d: pd.DataFrame) -> tuple:
    metrics = {}
    fits = {}
    coefs = []
    train, val, test = split(len(d))
    for name, x in models(d).items():
        y = d[L] / 1000 if name.startswith("L") else d[P]
        fit = sm.OLS(y, x).fit()
        learned = sm.OLS(y.iloc[train], x.iloc[train]).fit()
        if fit.model.rank != x.shape[1] or learned.model.rank != x.shape[1]:
            raise ValueError(name)
        fits[name] = fit
        se = np.sqrt(np.diag(hac(fit)))
        b = fit.params
        coefs.append(
            pd.DataFrame(
                dict(
                    model=name,
                    b=b,
                    se=se,
                    lo=b - 1.959964 * se,
                    hi=b + 1.959964 * se,
                    train_b=learned.params,
                )
            )
        )
        e = fit.resid
        v = x.drop(columns="const").corr()
        vif = pd.Series(np.diag(np.linalg.inv(v)), index=v.columns)
        vif.to_csv(OUT / f"{name}_vif.csv")
        cooks = fit.get_influence().cooks_distance[0]
        pd.DataFrame(dict(fitted=fit.fittedvalues, resid=e, cook=cooks)).to_parquet(
            OUT / f"{name}_diagnostics.parquet"
        )
        metrics[name] = dict(
            adj=fit.rsquared_adj,
            AIC=fit.aic,
            BIC=fit.bic,
            DW=durbin_watson(e),
            LB24=acorr_ljungbox(e, lags=[24]).iloc[0, 0],
            BP=het_breuschpagan(e, x)[0],
            VIF=vif.max(),
            cook_max=np.max(cooks),
            influential=int((cooks > 4 / len(d)).sum()),
            skew=e.skew(),
            kurtosis=e.kurt(),
        )
        for label, idx in [
            ("full", slice(None)),
            ("train", train),
            ("val", val),
            ("test", test),
        ]:
            pred = (fit if label == "full" else learned).predict(x.iloc[idx])
            obs = y.iloc[idx]
            if label == "test" and name == "P2":
                pd.DataFrame({"actual": obs, "P2": pred}).to_csv(OUT / "test_price.csv")
            metrics[name].update(
                {
                    label + "_r2": r2_score(obs, pred),
                    label + "_bias": (pred - obs).mean(),
                    label + "_mae": mean_absolute_error(obs, pred),
                    label + "_rmse": np.sqrt(mean_squared_error(obs, pred)),
                }
            )
    pd.concat(coefs).to_csv(OUT / "coefficients.csv")
    scores = pd.DataFrame(metrics).T
    scores.to_json(OUT / "metrics.json", orient="index", indent=2, double_precision=14)
    return fits, scores
