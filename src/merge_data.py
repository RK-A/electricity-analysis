import holidays
import pandas as pd
from .config import ZONE, CUT, OUT, DATA


def calendar(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Keep UTC keys even during the repeated local hour."""
    t = idx.tz_convert(ZONE)
    days = holidays.DE(years=set(t.year))
    return pd.DataFrame(
        dict(
            timestamp_local=t,
            hour=t.hour,
            day_of_week=t.dayofweek,
            month=t.month,
            season=[["Зима", "Весна", "Лето", "Осень"][m % 12 // 3] for m in t.month],
            is_weekend=t.dayofweek >= 5,
            is_holiday=[x in days for x in t.date],
            post=(idx >= CUT).astype(int),
        ),
        index=idx,
    )


def join(frames: dict) -> pd.DataFrame:
    a, b, c = frames.values()
    return a.join(b, how="inner", validate="one_to_one").join(
        c, how="inner", validate="one_to_one"
    )


def integrate(frames: dict) -> pd.DataFrame:
    d = join(frames)
    pd.DataFrame(
        [
            dict(
                source=k,
                clean=len(v),
                unique=v.index.nunique(),
                matched=len(d),
                lost=len(v) - len(d),
                share=len(d) / len(v),
            )
            for k, v in frames.items()
        ]
    ).to_csv(OUT / "merge.csv", index=False)
    d = d.join(calendar(d.index))
    d.to_parquet(DATA / "processed/merged.parquet")
    return d
