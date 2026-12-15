"""Validate native records before trimming weekly and daily buffers."""

import json
import numpy as np
import pandas as pd
from .config import RAW, DATA, OUT, GRID, CUT, L, F, T, H, B, W, C, R, P, CITIES


def audit(d: pd.DataFrame) -> dict:
    """Measure duplicate keys separately from identical rows."""
    return dict(
        rows=len(d),
        columns=len(d.columns),
        start=str(d.index.min()),
        end=str(d.index.max()),
        types=d.dtypes.astype(str).to_dict(),
        missing=d.isna().sum().to_dict(),
        missing_share=d.isna().mean().to_dict(),
        duplicates=int(d.reset_index().duplicated().sum()),
        duplicate_keys=int(d.index.duplicated().sum()),
        gaps=len(
            pd.date_range(d.index.min(), d.index.max(), freq="h").difference(d.index)
        ),
    )


def energy(code: int, name: str) -> pd.Series:
    rows = [
        x
        for f in sorted(RAW.glob(f"*/{code}_*.json"))
        for x in json.loads(f.read_bytes())["series"]
    ]
    d = pd.DataFrame(rows, columns=["time", name])
    d.index = pd.to_datetime(d.time, utc=True, unit="ms")
    if not d.index.is_unique or (d.index != d.index.floor("h")).any():
        raise ValueError(code)
    return d[name].astype(float)


def spatial(panel: pd.DataFrame) -> pd.DataFrame:
    """Require the same eight locations at each hour."""
    if panel.isna().any().any():
        raise ValueError("Missing city observations")
    return panel.groupby(level="timestamp_utc").mean()


def prepare() -> dict:
    qa = {}
    a = pd.concat([energy(410, L), energy(411, F)], axis=1)
    old, new = energy(251, P), energy(4169, P)
    if old.index.max() + pd.Timedelta(hours=1) != CUT or new.index.min() != CUT:
        raise ValueError("Zone boundary")
    c = pd.concat([old, new]).to_frame()
    c["bidding_zone"] = np.where(c.index < CUT, "DE-AT-LU", "DE-LU")
    cities = {}
    for i, city in enumerate(CITIES):
        obj = json.loads((RAW / "weather" / f"era{i}.json").read_bytes())
        if obj["utc_offset_seconds"] or list(obj["hourly_units"].values()) != [
            "iso8601",
            "°C",
            "%",
            "mm",
            "m/s",
            "%",
            "W/m²",
        ]:
            raise ValueError(city)
        d = pd.DataFrame(obj["hourly"])
        d.index = pd.to_datetime(d.pop("time"), utc=True)
        d.columns = [T, H, B, W, C, R]
        qa[city] = audit(d) | dict(grid=[obj["latitude"], obj["longitude"]])
        if (
            not d.index.is_unique
            or qa[city]["gaps"]
            or not (d.ge([-80, 0, 0, 0, 0, 0]) & d.le([60, 100, 300, 100, 100, 1500]))
            .all()
            .all()
        ):
            raise ValueError(city)
        d[[B, R]] = d[[B, R]].shift(-1)
        cities[city] = d.loc[GRID]
    panel = pd.concat(cities, names=["city", "timestamp_utc"])
    panel.to_parquet(DATA / "interim/cities.parquet")
    if not (a.gt(0) & a.lt(150000)).all().all() or not np.isfinite(c[P]).all():
        raise ValueError("Energy range")
    frames = {}
    for key, d in zip(["load", "weather", "price"], [a, spatial(panel), c]):
        qa[key] = audit(d)
        d = d.reindex(GRID)
        d.index.name = "timestamp_utc"
        if d.isna().any().any():
            raise ValueError(key)
        frames[key] = d
        qa[key]["clean"] = audit(d)
        d.to_parquet(DATA / "interim" / f"{key}.parquet")
    (OUT / "data_quality.json").write_text(
        json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return frames
