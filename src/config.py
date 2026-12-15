from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
OUT = ROOT / "results"
FIGURES = OUT / "figures"
GRID = pd.date_range(
    "2017", "2020", freq="h", inclusive="left", tz="UTC", name="timestamp_utc"
)
ZONE = "Europe/Berlin"
CUT = pd.Timestamp("2018-10-01", tz=ZONE).tz_convert("UTC")
L, T, P, H, B, W, C, R, F = (
    "load_mw temperature_c price_eur_mwh humidity_pct precipitation_mm wind_speed_ms cloud_cover_pct solar_radiation_wm2 forecast_mw".split()
)
COLS = [L, T, P, H, B, W, C, R]
LABEL = [
    "Нагрузка, ГВт",
    "Температура, °C",
    "Цена, €/МВт·ч",
    "Влажность, %",
    "Осадки, мм",
    "Ветер, м/с",
    "Облачность, %",
    "Радиация, Вт/м²",
]
CITIES = {
    "Berlin": (52.52, 13.41),
    "Hamburg": (53.55, 10),
    "München": (48.14, 11.58),
    "Frankfurt am Main": (50.11, 8.68),
    "Köln": (50.94, 6.96),
    "Stuttgart": (48.78, 9.18),
    "Leipzig": (51.34, 12.37),
    "Hannover": (52.37, 9.74),
}
