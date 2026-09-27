"""Checks for fit_layout's magenta anchors on synthetic card panels. Run: python -m recording.test_fit_layout"""
import cv2
import numpy as np

from recording.fit_layout import W, anchored, panel_anchors
from src.config import load_settings

UI = load_settings("src/config/settings_ryley.yaml")["ui"]
LOW, HIGH = (np.array(UI[k], np.uint8) for k in ("elixir_hsv_low", "elixir_hsv_high"))
MAGENTA, H = (230, 50, 210), 1170


def panel_frames(scale, dx, dy, n=24):
    """Blue card panels: 4 cost-drop rings and an elixir bar, `scale` times the base size and moved by (dx, dy) px.
    The bar's fill and some pink card art change from frame to frame, like a match."""
    rng = np.random.default_rng(1)
    p = lambda x, y: (round(dx + x * scale), round(dy + y * scale))
    out = []
    for i in range(n):
        f = np.full((H, W, 3), (120, 60, 20), np.uint8)
        for k in range(4):
            cv2.circle(f, p(168 + 102 * k, 1080), round(13 * scale), MAGENTA, max(2, round(4 * scale)))
        for _ in range(2):  # pink art on two random cards
            x, y = p(140 + 102 * rng.integers(4) + rng.integers(40), 990 + rng.integers(50))
            f[y:y + 14, x:x + 14] = MAGENTA
        cv2.circle(f, p(140, 1125), round(18 * scale), MAGENTA, -1)  # the big elixir drop
        (x1, y1), (x2, y2) = p(150, 1115), p(150 + 40 + 335 * (i % 9) / 8, 1135)
        f[y1:y2, x1:x2] = MAGENTA
        out.append(f)
    return out


def test_panel_anchors_and_mapping():
    """The drops and bar are found wherever the panel sits, and reference boxes follow them onto a channel."""
    ref, ch = panel_anchors(panel_frames(1.0, 0, 0), LOW, HIGH), panel_anchors(panel_frames(0.85, 40, 60), LOW, HIGH)
    assert ref["fit"] < 0.05 and ch["fit"] < 0.05, (ref["fit"], ch["fit"])
    assert np.allclose(ch["drops"], np.array(ref["drops"]) * 0.85 + 40, atol=2), (ref["drops"], ch["drops"])
    assert np.allclose(ch["bar"], np.array(ref["bar"]) * 0.85 + 60, atol=2), (ref["bar"], ch["bar"])
    m = anchored(ref, ch)
    card = [0.25, 0.85, 0.38, 0.93]  # frame-normalized, around the first drop
    want = [(card[0] * W * 0.85 + 40) / W, (card[1] * H * 0.85 + 60) / H, (card[2] * W * 0.85 + 40) / W,
            (card[3] * H * 0.85 + 60) / H]
    assert np.allclose(m(card), want, atol=0.006), (m(card), want)
    assert all(type(v) is float for v in m(card)), "numpy numbers can't be written to the settings YAML"
    r1, r2 = ref["bar"]
    bar_box = [0.28, (r1 + 3) / H, 0.96, (r2 - 3) / H]  # inside the reference bar: stays inside the channel's
    c1, c2 = ch["bar"]
    got = m(bar_box, bar=True)
    assert c1 / H <= got[1] < got[3] <= c2 / H, (got, c1 / H, c2 / H)
    assert panel_anchors([np.full((H, W, 3), (120, 60, 20), np.uint8)] * 3, LOW, HIGH) is None  # no panel


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
