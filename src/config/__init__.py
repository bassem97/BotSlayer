from pathlib import Path

import yaml

SETTINGS_PATH = Path(__file__).with_name("settings.yaml")


def load_settings(path=SETTINGS_PATH):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
