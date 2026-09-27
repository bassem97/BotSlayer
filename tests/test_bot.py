"""Checks for the bot's parts with fakes: no BlueStacks, no adb. Run: python -m tests.test_bot"""
import cv2
import numpy as np

from bot.eyes import Eyes, State
from tests.test_smoke import CFG, H, W, synth_frame


class FakeDetector:
    def __init__(self, labels):
        self.labels = labels

    def classify(self, crops):
        return [(self.labels[i % len(self.labels)], 0.9) for i in range(len(crops))]


def test_eyes_reads_a_battle():
    eyes = Eyes(CFG, FakeDetector(["Knight", "Giant", None, "Arrows", "Musketeer"]), {})
    s = eyes.read(synth_frame(elixir=6.0))
    assert s.screen == "battle" and s.hand == ["Knight", "Giant", None, "Arrows"] and s.next_card == "Musketeer", s
    assert abs(s.elixir - 6.0) < 0.5, s.elixir
    big = cv2.resize(synth_frame(elixir=6.0), (2 * W, 2 * H))  # the live window is not 540 wide
    assert eyes.read(big).screen == "battle"


def test_eyes_finds_known_buttons_and_nothing_else():
    tpl = np.repeat(np.random.default_rng(3).integers(0, 255, (40, 110, 1), np.uint8), 3, 2)  # grey: no magenta
    eyes = Eyes(CFG, FakeDetector(["Knight"]), {"ok": (tpl, "button"), "battle": (tpl[:, ::-1].copy(), "menu")})
    busy = np.full((H, W, 3), 90, np.uint8)
    busy[:, ::2] = 140  # a screen with no known button
    menu = busy.copy()
    menu[800:840, 200:310] = tpl[:, ::-1]
    s = eyes.read(menu)
    assert s.screen == "menu" and s.name == "battle", s
    assert abs(s.button[0] - 255 / W) < 0.01 and abs(s.button[1] - 820 / H) < 0.01, s.button
    assert eyes.read(busy).screen == "other"
    assert eyes.read(np.zeros((H, W, 3), np.uint8)).screen == "other"  # blank: minimised or loading


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
