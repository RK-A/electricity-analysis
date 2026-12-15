"""Export saved results as booktabs tables. Run with python -m src.export_tables."""

import json
import pandas as pd
from .config import CITIES, OUT, DATA, L, T, P, H, B, W, R, C, F
from .descriptive_statistics import describe

TABLES = OUT / "tables"


def fmt(x: float, n: int = 2) -> str:
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def table(name: str, headers: list, rows: list) -> None:
    """Write a booktabs fragment without floating environment."""
    content = [
        r"\begin{tabular}{@{}l" + "r" * (len(headers) - 1) + r"@{}}\toprule",
        " & ".join(headers) + r"\\\midrule",
    ]
    for i, row in enumerate(rows):
        if i and name == "coef" and row[0]:
            content.append(r"\midrule")
        content.append(" & ".join(map(str, row)) + r"\\")
    content.append(r"\bottomrule\end{tabular}")
    (TABLES / f"{name}.tex").write_text("\n".join(content), encoding="utf8")


def sci(p: float) -> str:
    a, b = f"{p:.1e}".split("e")
    return "$" + a.replace(".", "{,}") + r"\cdot10^{" + str(int(b)) + "}$"


def export_tables() -> None:
    """Read the completed analysis without downloading data or refitting models."""
    d = pd.read_parquet(DATA / "processed/merged.parquet")
    pairs = pd.read_csv(OUT / "pairs.csv")
    h = pd.read_csv(OUT / "hypothesis_results.csv")
    s = pd.read_csv(OUT / "sensitivity.csv", index_col=0)
    m = pd.read_json(OUT / "metrics.json", orient="index", precise_float=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    a = d[[L, F, T, H, B, W, C, R, P]].copy()
    a[[L, F]] /= 1000
    z = describe(a)
    codes = [L, F, T, H, B, W, C, R, P, "bidding_zone"]
    titles = [
        "Сетевая нагрузка",
        "Прогноз нагрузки",
        "Температура на 2 м",
        "Влажность на 2 м",
        "Осадки за час",
        "Ветер на 10 м",
        "Облачность",
        "Радиация",
        "Цена на сутки вперёд",
        "Торговая зона",
    ]
    units = ["МВт", "МВт", "°C", r"\%", "мм", "м/с", r"\%", "Вт/м²", "€/МВт·ч", "код"]
    table(
        "dict",
        ["Поле", "Тип", "Смысл", "Единица"],
        [
            [k.replace("_", r"\_"), str(d[k].dtype), title, u]
            for k, title, u in zip(codes, titles, units)
        ],
    )
    names = [
        "Нагрузка",
        "Прогноз",
        "Температура",
        "Влажность",
        "Осадки",
        "Ветер",
        "Облачность",
        "Радиация",
        "Цена",
    ]
    table(
        "stats",
        ["Ряд", "Среднее", "Мед.", "$s$", "$Q_1$", "$Q_3$", "Мин.", "Макс."],
        [
            [
                name,
                *[
                    fmt(row[k])
                    for k in ["mean", "50%", "std", "25%", "75%", "min", "max"]
                ],
            ]
            for name, (_, row) in zip(names, z.iterrows())
        ],
    )
    table(
        "moments",
        ["Ряд", "Дисперсия", "IQR", "Флаги"],
        [
            [name, fmt(row["var"]), fmt(row.iqr), int(row["flags"])]
            for name, (_, row) in zip(names, z.iterrows())
        ],
    )
    qa = json.loads((OUT / "data_quality.json").read_bytes())
    merge = pd.read_csv(OUT / "merge.csv")
    table(
        "quality",
        ["Источник", "Исходно", "NA", "Повторы", "Часы", "Ключи", "Потери", "Совпало"],
        [
            [
                name,
                sum(qa[k]["rows"] for k in keys),
                sum(sum(qa[k]["missing"].values()) for k in keys),
                sum(qa[k]["duplicate_keys"] for k in keys),
                row.clean,
                row["unique"],
                row.lost,
                fmt(row.share * 100, 0) + r"\%",
            ]
            for name, keys, (_, row) in zip(
                ["Нагрузка", "Погода", "Цена"],
                [["load"], CITIES, ["price"]],
                merge.iterrows(),
            )
        ],
    )
    table(
        "pairs",
        [
            "Пара",
            "$r$",
            "95\\% ДИ",
            "$p_r$",
            r"$\rho$",
            "95\\% ДИ",
            r"$p_\rho$",
            "$r_X$",
        ],
        [
            [
                name,
                fmt(v.r, 3),
                fmt(v.lo) + " … " + fmt(v.hi),
                fmt(v.p, 3),
                fmt(v.rho, 3),
                fmt(v.low) + " … " + fmt(v.high),
                fmt(v.p_rank, 3),
                fmt(v.adjusted, 3),
            ]
            for name, (_, v) in zip(
                ["T, L", "L, P", "W, P", "R, P", "H, L", "T, P"], pairs.iterrows()
            )
        ],
    )
    short = {T: "T", L: "L", P: "P", W: "W", H: "H", B: "B", C: "C", R: "R"}
    for method in ["pearson", "spearman", "weather_corr"]:
        mat = pd.read_csv(OUT / f"{method}.csv", index_col=0)
        table(
            method,
            ["", *[short[c] for c in mat.columns]],
            [[short[k], *map(fmt, v)] for k, v in mat.iterrows()],
        )
    table(
        "specs",
        ["Модель", "Что оцениваем", "Все признаки", "Что добавили"],
        [
            ["L0", "Нагрузка", "$X$", "Базовая модель"],
            ["L1", "Нагрузка", "$X,T$", "$T$ к L0"],
            ["L2", "Нагрузка", "$X,T,T^2$", "$T^2$ к L1"],
            ["P0", "Цена", "$X$", "Базовая модель"],
            ["P1", "Цена", "$X,L$", "$L$ к P0"],
            ["P2", "Цена", "$X,L,T,T^2,W,R/100,H$", "Погоду к P1"],
        ],
    )
    table(
        "hyp",
        ["Гипотеза", "Статистика", "$p$", "$p$ после поправки Холма", "$H_0$"],
        [
            [
                name,
                ("$Q$" if v.model == "P2" else "$z$") + " = " + fmt(v.stat),
                sci(v.p),
                sci(v.holm),
                "отвергнута" if v.reject else "не отклонена",
            ]
            for name, (_, v) in zip(["1. L2", "2. P1", "3. P2"], h.iterrows())
        ],
    )
    coef = pd.read_csv(OUT / "coefficients.csv", index_col=0)
    rows = []
    previous = None
    for k, v in coef.iterrows():
        if k in ["GW", "T", "T2", "W", "R", "H"]:
            rows.append(
                [
                    v.model if v.model != previous else "",
                    {"T2": "$T^2$", "GW": "$L$", "R": "$R/100$"}.get(k, k),
                    *[fmt(v[i], 4) for i in ["b", "se", "lo", "hi"]],
                ]
            )
            previous = v.model
    table(
        "coef",
        ["Модель", "Признак", "Коэффициент", "SE (HAC)", "Нижняя", "Верхняя"],
        rows,
    )
    table(
        "metrics",
        ["Модель", "$R^2$", r"$\bar R^2$", "MAE", "RMSE"],
        [
            [
                k,
                fmt(v.full_r2, 3),
                fmt(v.adj, 3),
                fmt(v.full_mae),
                fmt(v.full_rmse),
            ]
            for k, v in m.iterrows()
        ],
    )
    table(
        "test",
        ["Модель", "MAE вал.", "RMSE вал.", "MAE тест", "RMSE тест", "$R^2$ тест"],
        [
            [
                k,
                *[fmt(v[j]) for j in ["val_mae", "val_rmse", "test_mae", "test_rmse"]],
                fmt(v.test_r2, 3),
            ]
            for k, v in m.iterrows()
        ],
    )
    table(
        "sens",
        ["Выборка", "$n$", "$T^2$", "$L$", r"$\Delta R^2$", "$W$", "Макс. $p$"],
        [
            [
                k,
                int(v.n),
                fmt(v.T2, 4),
                fmt(v.GW, 3),
                fmt(v.delta, 3),
                fmt(v.wind),
                sci(max(v.p1, v.p2, v.p3)),
            ]
            for k, v in s.iterrows()
        ],
    )


if __name__ == "__main__":
    try:
        export_tables()
    except FileNotFoundError as exc:
        raise SystemExit(
            f"Нет файла {exc.filename}. Сначала выполните python run_analysis.py"
        ) from exc
    print(f"Таблицы сохранены в {TABLES}")
