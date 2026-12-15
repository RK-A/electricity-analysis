from .download import smard


def prices() -> None:
    for code in (251, 4169):
        smard("electricity_prices", code)
