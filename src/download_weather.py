from urllib.parse import urlencode
from .config import CITIES
from .download import get


def weather() -> None:
    """Verify city centres against GeoNames before requesting ERA5."""
    for i, (city, (lat, lon)) in enumerate(CITIES.items()):
        url = "https://geocoding-api.open-meteo.com/v1/search?" + urlencode(
            dict(name=city, countryCode="DE", language="de")
        )
        loc = get("weather", f"geo{i}", url, "results")["results"]
        if not any(
            x["country_code"] == "DE"
            and abs(x["latitude"] - lat) < 0.05
            and abs(x["longitude"] - lon) < 0.05
            for x in loc
        ):
            raise ValueError(city)
        q = dict(
            latitude=lat,
            longitude=lon,
            start_date="2017-01-01",
            end_date="2020-01-01",
            timezone="GMT",
            models="era5",
            wind_speed_unit="ms",
            hourly="temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,cloud_cover,shortwave_radiation",
        )
        get(
            "weather",
            f"era{i}",
            "https://archive-api.open-meteo.com/v1/archive?" + urlencode(q),
            "hourly",
        )
