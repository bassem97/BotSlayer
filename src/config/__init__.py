from pathlib import Path

import yaml

SETTINGS_PATH = Path(__file__).with_name("settings.yaml")
LAYOUTS_PATH = Path(__file__).with_name("layouts.yaml")


def load_settings(path=SETTINGS_PATH):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def settings_for(video, layouts=LAYOUTS_PATH):
    """Settings file for a clip, from the longest clip-name prefix in layouts.yaml; settings.yaml if none matches.
    None = the channel never shows the hand (the clip can't be read)."""
    table = yaml.safe_load(Path(layouts).read_text(encoding="utf-8")) if Path(layouts).exists() else {}
    name = Path(video).name
    hits = [p for p in (table or {}) if name.startswith(p)]
    if not hits:
        return SETTINGS_PATH
    target = table[max(hits, key=len)]
    return None if target is None else Path(layouts).with_name(target)
