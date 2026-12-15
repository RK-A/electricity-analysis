"""Tests use tiny fixtures and optional checks against analysis artifacts."""

import pandas as pd
import numpy as np
import pytest
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from src.config import GRID, DATA, OUT, CUT, T, L
from src.merge_data import join, calendar
from src.preprocessing import spatial
from src.regression_analysis import models, hac, split
from src.descriptive_statistics import describe
from src import export_tables as tex


def test_dst():
    t = calendar(
        pd.to_datetime(
            [
                "2018-03-25 00:00",
                "2018-03-25 01:00",
                "2018-10-28 00:00",
                "2018-10-28 01:00",
            ],
            utc=True,
        )
    )
    assert list(t.hour) == [1, 3, 2, 2]
    assert t.timestamp_local.is_unique


def test_city_mean():
    d = pd.DataFrame(
        {"x": [1.0, 3.0, 5.0, 7.0]},
        index=pd.MultiIndex.from_product(
            [["a", "b"], GRID[:2]], names=["city", "timestamp_utc"]
        ),
    )
    assert spatial(d).x.tolist() == [3.0, 5.0]


def test_join():
    a = pd.DataFrame({"x": [1, 2]}, index=GRID[:2])
    b = pd.DataFrame({"y": [2, 3]}, index=GRID[1:3])
    assert len(join(dict(a=a, b=b, c=b.rename(columns={"y": "z"})))) == 1


def test_dup():
    d = pd.DataFrame({"x": [1.0, 2.0]}, index=[GRID[0]] * 2)
    with pytest.raises(pd.errors.MergeError):
        join(dict(a=d, b=d.add_prefix("b"), c=d.add_prefix("c")))


def test_stats():
    s = describe(pd.DataFrame({"x": [1.0, 2.0, 3.0]})).loc["x"]
    assert s["mean"] == 2 and s["var"] == s.iqr == 1


def test_design():
    d = calendar(GRID[:48])
    for k in [T, L, "humidity_pct", "wind_speed_ms", "solar_radiation_wm2"]:
        d[k] = 3.0
    x = models(d)
    assert x["P2"].T2.eq(9.0).all() and x["P1"].GW.eq(0.003).all()
    assert "is_weekend" not in x["L2"]


def test_split():
    a, b, c = split(len(GRID))
    assert GRID[a][-1] < GRID[b][0] <= GRID[b][-1] < GRID[c][0]
    assert sum(len(GRID[k]) for k in [a, b, c]) == len(GRID)


def test_export(tmp_path, monkeypatch):
    monkeypatch.setattr(tex, "TABLES", tmp_path)
    tex.table("a", ["A", "B"], [["x", tex.fmt(1.25)]])
    assert "x & 1,25" in (tmp_path / "a.tex").read_text(encoding="utf8")


def test_hac():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(500, 3)))
    fit = sm.OLS(pd.Series(rng.normal(size=500)), sm.add_constant(x)).fit()
    np.testing.assert_allclose(
        hac(fit, 24), cov_hac(fit, nlags=24, use_correction=False), atol=1e-12
    )


@pytest.mark.skipif(
    not (OUT / "hypothesis_results.csv").exists(), reason="run analysis first"
)
def test_real_data():
    d = pd.read_parquet(DATA / "processed/merged.parquet")
    assert d.index.equals(GRID) and not d.isna().any().any()
    assert d.loc[CUT, "bidding_zone"] == "DE-LU"
    assert d.loc[CUT - pd.Timedelta(hours=1), "bidding_zone"] == "DE-AT-LU"
    h = pd.read_csv(OUT / "hypothesis_results.csv")
    assert (h.reject == (h.holm < 0.05)).all() and h.notna().all().all()


@pytest.mark.skipif(not (OUT / "sensitivity.csv").exists(), reason="run analysis first")
def test_export_saved_results(tmp_path, monkeypatch):
    dest = tmp_path / "tables"
    monkeypatch.setattr(tex, "TABLES", dest)
    tex.export_tables()
    assert len(list(dest.glob("*.tex"))) == 14
    for path in dest.glob("*.tex"):
        content = path.read_text(encoding="utf8")
        assert content.startswith(r"\begin{tabular}")
        assert content.endswith(r"\end{tabular}")
        assert "bound method" not in content
        assert r"\newcommand" not in content


@pytest.mark.skipif(
    not (OUT / "quintile_prices.csv").exists(), reason="run analysis first"
)
def test_price_grid():
    """All hours must appear once, and the weighted price must equal the raw mean."""
    from src.config import P

    d = pd.read_parquet(DATA / "processed/merged.parquet")
    price = pd.read_csv(OUT / "quintile_prices.csv", index_col=0)
    count = pd.read_csv(OUT / "quintile_counts.csv", index_col=0)
    assert count.shape == price.shape == (5, 5)
    assert count.to_numpy().sum() == len(d)
    assert np.average(price, weights=count) == pytest.approx(d[P].mean())


@pytest.mark.skipif(not (OUT / "test_price.csv").exists(), reason="run analysis first")
def test_plotted_holdout():
    """Reconstruct the plotted prices with coefficients estimated only on train."""
    from src.config import P

    d = pd.read_parquet(DATA / "processed/merged.parquet")
    test = split(len(d))[2]
    frame = pd.read_csv(OUT / "test_price.csv", index_col=0, parse_dates=True)
    coef = pd.read_csv(OUT / "coefficients.csv", index_col=0)
    prediction = models(d)["P2"].iloc[test] @ coef.loc[coef.model == "P2", "train_b"]
    assert frame.index.equals(prediction.index)
    np.testing.assert_allclose(frame.P2, prediction)
    np.testing.assert_allclose(frame.actual, d[P].iloc[test])
