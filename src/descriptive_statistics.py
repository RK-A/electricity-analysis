import pandas as pd
from .config import OUT, DATA, P, T, L, F
from .merge_data import calendar


def describe(d: pd.DataFrame) -> pd.DataFrame:
    """Sample moments and Tukey flags, without trimming."""
    x = d.select_dtypes("number")
    s = x.describe().T
    s["var"] = x.var()
    s["iqr"] = s["75%"] - s["25%"]
    s["flags"] = ((x < s["25%"] - 1.5 * s.iqr) | (x > s["75%"] + 1.5 * s.iqr)).sum()
    s["skew"] = x.skew()
    s["kurtosis"] = x.kurt()
    return s


def individual(key: str, d: pd.DataFrame) -> None:
    describe(d).to_csv(OUT / f"{key}_stats.csv")
    cal = calendar(d.index)
    x = d.select_dtypes("number")
    for col in ["season", "hour", "day_of_week", "is_weekend", "month"]:
        x.groupby(cal[col]).mean().to_csv(OUT / f"{key}_{col}.csv")
    x.groupby(x.index.year).mean().to_csv(OUT / f"{key}_year.csv")
    for name, v in d.join(cal).drop(columns=["timestamp_local"]).items():
        if name not in x:
            pd.concat(
                [v.value_counts(), v.value_counts(normalize=True)], axis=1
            ).to_csv(OUT / f"freq_{name}.csv")
    if P in x:
        p = x[P]
        p.rolling(168).agg(["mean", "std"]).to_csv(OUT / "rolling.csv")
        p.quantile([0.01, 0.05, 0.95, 0.99, 0.999]).to_csv(OUT / "quantiles.csv")
        p.groupby([cal.hour, cal.is_weekend]).agg(
            ["mean", "std", lambda g: (g < 0).mean()]
        ).to_csv(OUT / "negative.csv")
    if T in x:
        panel = pd.read_parquet(DATA / "interim/cities.parquet")
        panel.groupby(level=0).agg(["mean", "std", "min", "max"]).to_csv(
            OUT / "cities.csv"
        )
        x.corr().to_csv(OUT / "weather_corr.csv")
    if L in x:
        describe((x[L] - x[F]).to_frame("forecast_error")).to_csv(OUT / "forecast.csv")
    for col in x:
        pd.concat([x[col].nsmallest(), x[col].nlargest()]).to_csv(
            OUT / f"extremes_{col}.csv"
        )
