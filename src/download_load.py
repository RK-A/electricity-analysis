from .download import smard


def load() -> None:
    for code in (410, 411):
        smard("electricity_load", code)
