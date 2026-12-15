"""Time series, distributions and regression diagnostics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.dates as dates
import pandas as pd
import seaborn as sns
from scipy import stats
from .config import FIGURES, OUT, COLS, LABEL, CITIES, L, T, P, ZONE
from .correlation_analysis import PAIRS

BLUE, GREEN, ORANGE, PURPLE = "#205e9d", "#10775b", "#c45117", "#69419c"
sns.set_theme(
    style="whitegrid",
    font_scale=0.91,
    rc={
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.35,
        "pdf.fonttype": 42,
    },
)


def save(fig, key: str) -> None:
    fig.tight_layout(pad=0.7)
    fig.savefig(FIGURES / f"{key}.pdf", bbox_inches="tight")
    plt.close(fig)


def label(col: str) -> str:
    return LABEL[COLS.index(col)]


def matrix(d: pd.DataFrame, key: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    names = list(map(label, d.columns))
    sns.heatmap(
        d.corr(),
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-1,
        vmax=1,
        xticklabels=names,
        yticklabels=names,
        ax=ax,
    )
    save(fig, key)


def individual(key: str, d: pd.DataFrame) -> None:
    col = d.columns[0]
    color = {L: BLUE, T: GREEN, P: ORANGE}[col]
    s = d[col] / (1000 if col == L else 1)
    t = s.index.tz_convert(ZONE)
    fig = plt.figure(figsize=(9, 5.1))
    ax = fig.add_subplot(211)
    day = s.resample("D").mean()
    ax.plot(day, color=color, lw=0.9, label="Среднее за сутки (UTC)")
    ax.plot(
        day.rolling(30).mean(),
        color="#222e40",
        lw=1.8,
        label="Скользящее среднее за 30 суток",
    )
    ax.xaxis.set_major_formatter(dates.DateFormatter("%m.%Y"))
    ax.set_ylabel(label(col))
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        borderaxespad=0,
        frameon=False,
        handlelength=3,
    )
    a, b = fig.add_subplot(223), fig.add_subplot(224)
    if col == T:
        a.plot(day.resample("MS").mean(), color=color)
        a.xaxis.set_major_locator(dates.YearLocator())
        a.xaxis.set_major_formatter(dates.DateFormatter("%Y"))
        a.set(xlabel="Среднее за месяц · UTC", ylabel=label(col))
        for city, (lat, lon) in CITIES.items():
            b.scatter(lon, lat, color=color, s=22)
            b.annotate(
                city, (lon, lat), xytext=(4, 3), textcoords="offset points", fontsize=9
            )
        b.set(
            xlim=(6, 15.4),
            ylim=(47.8, 54.4),
            xlabel="Долгота, ° в. д.",
            ylabel="Широта, ° с. ш.",
        )
        matrix(d, "weather_matrix")
        fig2, axes = plt.subplots(2, 3, figsize=(12, 6))
        for x, k in zip(axes.flat, d):
            x.hist(d[k], bins=35, color=color, linewidth=0.25)
            x.set(xlabel=label(k), ylabel="Часы")
        save(fig2, "weather_hist")
    else:
        for mask, name, c in [
            (t.dayofweek < 5, "Пн–пт", color),
            (t.dayofweek >= 5, "Сб–вс", "#546475"),
        ]:
            a.plot(s[mask].groupby(t.hour[mask]).mean(), label=name, color=c, lw=2)
        a.set(xlabel="Час · Берлин", ylabel=label(col), xticks=[0, 6, 12, 18, 23])
        a.legend(fontsize=9, ncol=2, loc="upper center")
        a.set_ylim(top=a.get_ylim()[1] + 0.22 * np.ptp(a.get_ylim()))
        b.hist(s, bins=55, color=color, linewidth=0.25)
        b.set(xlabel=label(col), ylabel="Часы")
    save(fig, key)
    fig, axes = plt.subplots(3, 2, figsize=(12, 8))
    de = pd.read_parquet(OUT / f"{key}_mstl.parquet") / (1000 if col == L else 1)
    for ax, (_, v), title in zip(
        axes.flat, de.items(), ["Тренд", "Сутки", "Неделя", "Остаток"]
    ):
        if title in ["Сутки", "Неделя"]:
            v = v.iloc[:336]
        ax.plot(v, color=color, lw=0.7)
        ax.set(ylabel=label(col), title=title + " · UTC")
        ax.xaxis.set_major_formatter(
            dates.ConciseDateFormatter(ax.xaxis.get_major_locator())
        )
    pd.read_csv(OUT / f"{key}_acf.csv", index_col=0).plot(
        ax=axes[2, 0], color=[color, "gray"], xlabel="Лаг, ч", ylabel="ACF"
    )
    axes[2, 1].boxplot(
        [s[t.month % 12 // 3 == i] for i in range(4)],
        tick_labels=["Зима", "Весна", "Лето", "Осень"],
    )
    axes[2, 1].set(ylabel=label(col), xlabel="Сезон · Берлин")
    save(fig, key + "_mstl")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    z = s.groupby([t.dayofweek, t.hour]).mean().unstack()
    z.index = "Пн Вт Ср Чт Пт Сб Вс".split()
    sns.heatmap(z, cmap="crest", ax=axes[0], cbar_kws={"label": label(col)})
    axes[0].set(xlabel="Час · Берлин")
    if col == P:
        s.rolling(168).std().plot(
            ax=axes[1], color=color, ylabel="СКО, €/МВт·ч", xlabel="Окно 168 ч · UTC"
        )
    else:
        z.mean(axis=1).plot.bar(
            ax=axes[1], color=color, ylabel=label(col), xlabel="День · Берлин"
        )
    save(fig, key + "_profile")


def joint(d: pd.DataFrame, fits: dict) -> None:
    a = d[COLS].copy()
    a[L] /= 1000
    matrix(a, "matrix")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (u, v) in zip(axes.flat, PAIRS):
        x, y = a[u], a[v]
        ax.hexbin(x, y, gridsize=45, cmap="Blues", bins="log", mincnt=1)
        g = a.groupby(pd.cut(x, 35))[[u, v]].mean()
        ax.plot(g[u], g[v], color=ORANGE, marker=".", lw=1.7)
        ax.set(xlabel=label(u), ylabel=label(v))
    save(fig, "pairs")
    fig, (ax, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    m = fits["L2"]
    x = a[T]
    part = m.params["T"] * x + m.params.T2 * x**2
    z = pd.DataFrame(dict(x=x, y=part + m.resid)).groupby(pd.cut(x, 30)).mean()
    ax.scatter(z.x, z.y, color=GREEN, s=16)
    ax.plot(x.sort_values(), part.loc[x.sort_values().index], color=PURPLE)
    ax.set(xlabel=label(T), ylabel="Разность с 0 °C, ГВт")
    groups = a.groupby(pd.qcut(a[L], 5))
    b.boxplot(
        [v[P] for _, v in groups],
        showfliers=False,
        tick_labels=[f"{v[L].mean():.1f}" for _, v in groups],
    )
    b.set(xlabel="Средняя нагрузка квинтиля, ГВт", ylabel=label(P))
    save(fig, "conditional")
    for name, m in fits.items():
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        stats.probplot(m.resid, plot=axes[0])
        axes[1].hexbin(
            m.fittedvalues, m.resid, bins="log", gridsize=45, cmap="Purples", mincnt=1
        )
        unit = "ГВт" if name.startswith("L") else "€/МВт·ч"
        axes[1].set(xlabel="Оценка, " + unit, ylabel="Остаток, " + unit)
        from statsmodels.graphics.tsaplots import plot_acf

        plot_acf(m.resid, lags=168, ax=axes[2], fft=True, title="ACF остатков · лаг, ч")
        save(fig, name + "_resid")
