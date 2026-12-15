"""Figures for the weekly, conditional-price and holdout analyses."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from .config import L, P, W, OUT
from .regression_analysis import split
from .visualization import BLUE, ORANGE, GREEN, PURPLE, save, label


def fmt(x: float, n: int) -> str:
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def weekly(d: pd.DataFrame) -> None:
    """Summarise the same local hours across all calendar weeks."""
    days = "Пн Вт Ср Чт Пт Сб Вс".split()
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5))
    for ax, col, shade, key in zip(axes, (L, P), (BLUE, ORANGE), ("load", "price")):
        grid = d.groupby(["day_of_week", "hour"])[col].mean().unstack()
        grid.index = days
        sns.heatmap(
            grid,
            cmap=sns.light_palette(shade, as_cmap=True),
            cbar_kws={"pad": 0.02, "aspect": 14},
            ax=ax,
            xticklabels=1,
            yticklabels=1,
            linewidths=0.25,
            linecolor="white",
        )
        ax.set(title=label(col), xlabel=None, ylabel=None)
        ax.tick_params(axis="both", rotation=0, pad=2, length=0)
        grid.to_csv(OUT / f"weekly_{key}.csv")
    axes[1].set_xlabel("Начало часа по времени Берлина")
    save(fig, "weekly_grid")

    shares = d[P].lt(0).groupby([d.hour, d.is_weekend]).mean().unstack() * 100
    fig, ax = plt.subplots(figsize=(8.5, 2.45))
    for we, offset, c, name in [
        (False, -0.2, BLUE, "Пн–пт"),
        (True, 0.2, ORANGE, "Сб–вс"),
    ]:
        ax.bar(
            shares.index + offset,
            shares[we],
            width=0.39,
            color=c,
            linewidth=0,
            label=name,
        )
    ax.set(
        xticks=shares.index,
        xlim=(-0.6, 23.6),
        xlabel="Час по времени Берлина",
        ylabel="Доля часов, %",
    )
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", frameon=False, ncol=2)
    save(fig, "negative_hours")
    shares.to_csv(OUT / "negative_hours.csv")


def price_grid(d: pd.DataFrame) -> tuple:
    """Compute price means and cell sizes for the empirical wind/load quintiles."""
    load, load_edges = pd.qcut(d[L], 5, labels=False, retbins=True)
    wind, wind_edges = pd.qcut(d[W], 5, labels=False, retbins=True)
    groups = d[P].groupby([wind, load])
    return groups.mean().unstack(), groups.size().unstack(), load_edges, wind_edges


def conditional_price(d: pd.DataFrame) -> None:
    """Compare marginal and stratified hourly price distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    for ax, col, color in zip(axes, (L, W), (BLUE, GREEN)):
        group = d.groupby(pd.qcut(d[col], 20, labels=False))
        x = group[col].mean()
        y = group[P]
        ax.fill_between(
            x,
            y.quantile(0.25),
            y.quantile(0.75),
            color=color,
            alpha=0.19,
            label="От Q1 до Q3",
        )
        ax.plot(x, y.mean(), color=color, lw=2, marker="o", ms=4, label="Среднее")
        ax.axhline(0, color="#657080", lw=0.8)
        ax.set_xlabel(label(col))
    axes[0].set_ylabel(label(P))
    axes[0].legend(loc="upper left", frameon=False, fontsize=10)
    axes[1].legend(loc="upper right", frameon=False, fontsize=10)
    save(fig, "price_bands")

    means, counts, le, we = price_grid(d)
    means.to_csv(OUT / "quintile_prices.csv")
    counts.to_csv(OUT / "quintile_counts.csv")

    def intervals(edges: np.ndarray, digits: int) -> list:
        return [f"{fmt(a, digits)}–{fmt(b, digits)}" for a, b in zip(edges, edges[1:])]

    fig, ax = plt.subplots(figsize=(8.5, 3.75))
    sns.heatmap(
        means,
        ax=ax,
        annot=means.map(lambda v: fmt(v, 1)),
        fmt="",
        cmap="YlGnBu",
        linewidths=1,
        linecolor="white",
        xticklabels=intervals(le, 1),
        yticklabels=intervals(we, 2),
        annot_kws={"fontsize": 12},
        cbar_kws={"label": label(P), "pad": 0.02},
    )
    ax.set(xlabel=label(L), ylabel=label(W))
    ax.tick_params(axis="both", rotation=0, length=0)
    save(fig, "load_wind")


def test_plots(d: pd.DataFrame, scores: pd.DataFrame) -> None:
    """Use predictions from the training fit, never in-sample fitted values."""
    prices = pd.read_csv(OUT / "test_price.csv", index_col=0, parse_dates=True)
    observed = d[P].iloc[split(len(d))[2]]
    pd.testing.assert_index_equal(prices.index, observed.index, exact=False)
    np.testing.assert_allclose(observed, prices.actual)
    diff = prices.P2 - prices.actual
    np.testing.assert_allclose(np.sqrt((diff**2).mean()), scores.loc["P2", "test_rmse"])
    week = prices.rolling(168).mean().dropna()
    fig, (ax, b) = plt.subplots(
        2, 1, figsize=(8.5, 4.35), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    ax.plot(week.index, week.actual, label="Фактическая цена", color=ORANGE, lw=2)
    ax.plot(week.index, week.P2, label="Модель P2", color=PURPLE, lw=2)
    ax.set_ylabel(label(P))
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        frameon=False,
        ncol=2,
        borderaxespad=0,
    )
    gap = week.P2 - week.actual
    b.fill_between(week.index, 0, gap, color=PURPLE, alpha=0.27)
    b.plot(gap, color=PURPLE, lw=1.3)
    b.axhline(0, color="#33404d", lw=0.9)
    b.set(
        ylabel="Ошибка,\n€/МВт·ч",
        xlabel="Дата окончания недельного окна · UTC",
        xlim=(week.index.min(), week.index.max()),
    )
    b.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=[1, 15]))
    b.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    save(fig, "test_trajectory")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.15))
    labels = ["Обучение", "Валидация", "Тест"]
    for ax, prefix, unit in zip(axes, ["L", "P"], ["ГВт", "€/МВт·ч"]):
        for i, col in enumerate(["#7a8999", BLUE if prefix == "L" else ORANGE, PURPLE]):
            name = prefix + str(i)
            vals = scores.loc[name, ["train_rmse", "val_rmse", "test_rmse"]]
            ax.bar(
                np.arange(3) + (i - 1) * 0.26,
                vals,
                width=0.24,
                color=col,
                label=name,
                linewidth=0,
            )
        ax.set(xticks=[0, 1, 2], xticklabels=labels, ylabel="RMSE, " + unit)
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            frameon=False,
            ncol=3,
            fontsize=10,
            borderaxespad=0,
            columnspacing=1.1,
        )
    save(fig, "split_rmse")


def analysis_plots(d: pd.DataFrame, scores: pd.DataFrame) -> None:
    """Use GW for the figures and preserve the original frame in MW."""
    a = d.copy()
    a[L] /= 1000
    weekly(a)
    conditional_price(a)
    test_plots(a, scores)
