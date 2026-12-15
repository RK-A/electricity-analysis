"""Immutable response cache with per-file provenance."""

import hashlib
import json
import logging
import threading
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from .config import RAW, GRID, CUT

local = threading.local()


def get(folder: str, name: str, url: str, key: str) -> dict:
    path = RAW / folder / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = path.with_suffix(".meta")
    if meta.exists() and path.exists():
        raw = path.read_bytes()
        m = json.loads(meta.read_bytes())
        if m["url"] != url or hashlib.sha256(raw).hexdigest() != m["sha256"]:
            raise ValueError(path)
    else:
        if not hasattr(local, "session"):
            local.session = requests.Session()
            local.session.mount(
                "https://",
                HTTPAdapter(
                    max_retries=Retry(
                        total=5,
                        backoff_factor=1,
                        status_forcelist=[429, 500, 502, 503, 504],
                    )
                ),
            )
        logging.info("GET %s", url)
        r = local.session.get(url, timeout=(12, 90))
        r.raise_for_status()
        raw = r.content
        if not json.loads(raw).get(key):
            raise ValueError((url, raw[:200]))
        path.write_bytes(raw)
        meta.write_text(
            json.dumps(
                dict(
                    url=url,
                    utc=datetime.now(timezone.utc).isoformat(),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    license="GeoNames CC BY"
                    if name.startswith("geo")
                    else "CC BY 4.0; see data/README.md for price caveat",
                )
            ),
            encoding="utf8",
        )
    obj = json.loads(raw)
    if not obj.get(key):
        raise ValueError(path)
    return obj


def smard(folder: str, code: int) -> None:
    """Download weekly blocks overlapping the study window."""
    base = f"https://www.smard.de/app/chart_data/{code}/DE/"
    ts = get(folder, str(code), base + "index_hour.json", "timestamps")["timestamps"]
    start = CUT if code == 4169 else GRID[0]
    end = CUT if code == 251 else GRID[-1]

    def fetch(t: int) -> None:
        name = f"{code}_DE_hour_{t}"
        get(folder, name, base + name + ".json", "series")

    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                fetch,
                [
                    t
                    for i, t in enumerate(ts)
                    if t <= end.timestamp() * 1000
                    and (i + 1 == len(ts) or ts[i + 1] > start.timestamp() * 1000)
                ],
            )
        )


if __name__ == "__main__":
    from .download_weather import weather
    from .download_load import load
    from .download_prices import prices

    logging.basicConfig(level=logging.INFO)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda f: f(), [weather, load, prices]))
