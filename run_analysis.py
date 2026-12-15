"""Run from repository root, no network needed with intact cache."""

import argparse
import logging
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mpl"))
import numpy as np
from src.download_weather import weather
from src.download_prices import prices
from src.download_load import load
from src.preprocessing import prepare
from src.config import OUT, DATA, FIGURES
from src import descriptive_statistics, visualization
from src.analysis_plots import analysis_plots
from src.time_series_analysis import decompose
from src.merge_data import integrate
from src.correlation_analysis import correlations
from src.regression_analysis import evaluate
from src.hypothesis_testing import tests
from src.sensitivity_analysis import sensitivity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["download", "preprocess", "analysis"], default="analysis"
    )
    stage = parser.parse_args().stage
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    np.random.seed(42)
    for folder in (
        OUT,
        DATA / "interim",
        DATA / "processed",
        FIGURES,
    ):
        folder.mkdir(parents=True, exist_ok=True)
    load()
    weather()
    prices()
    if stage == "download":
        return
    frames = prepare()
    if stage == "preprocess":
        return
    for key, v in frames.items():
        logging.info("EDA %s", key)
        descriptive_statistics.individual(key, v)
        decompose(v.iloc[:, 0], key)
        visualization.individual(key, v)
    d = integrate(frames)
    logging.info("Bootstrap")
    correlations(d)
    f, m = evaluate(d)
    h = tests(f)
    h.to_csv(OUT / "hypothesis_results.csv", index=False)
    sensitivity(d, f)
    visualization.joint(d, f)
    analysis_plots(d, m)
    logging.info("Complete")


if __name__ == "__main__":
    main()
