"""Draw the reconstructed state (or the calibration boxes) onto a frame."""
import textwrap

import cv2
import numpy as np

TEAM_COLORS = {"friendly": (255, 170, 0), "enemy": (40, 40, 230)}  # BGR
WHITE, YELLOW, MAGENTA, GREEN, CYAN = (255, 255, 255), (0, 220, 255), (255, 0, 255), (0, 255, 0), (255, 255, 0)
PANEL_WIDTH = 340


def _text(img, s, org, color=WHITE, scale=0.45):
    # Solid backing box, not a thick outline: Hershey glyph advance grows with thickness, so outlines drift.
    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (org[0] - 2, org[1] - h - 3), (org[0] + w + 2, org[1] + base), (0, 0, 0), -1)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _side(label, hand, next_card, elixir):
    elixir = "?" if elixir is None else f"{elixir:.1f}"
    return [f"{label}  elixir {elixir}", "  " + ", ".join(c or "?" for c in hand), f"  next: {next_card or '?'}"]


def draw_state(frame, state, arena, recent_events=()):
    """Frame with unit boxes and tower marks, plus a side panel with hands, elixir, events and advice.

    The text lives in a panel beside the frame so it never covers the UI being read.
    """
    img = frame.copy()
    for u in state.friendly_units + state.enemy_units:
        color = TEAM_COLORS[u["team"]]
        p1, p2 = arena.to_pixels(*u["bbox"][:2], img.shape), arena.to_pixels(*u["bbox"][2:], img.shape)
        cv2.rectangle(img, p1, p2, color, 2)
        _text(img, f"{u['type']} #{u['id']}", (p1[0], max(12, p1[1] - 4)), color)
    for name, status in state.towers.items():
        if status == "destroyed":
            _text(img, "X", arena.to_pixels(*arena.towers[name], img.shape), (0, 0, 255), 0.8)

    lines = [(f"t {state.timestamp:.1f}s", WHITE), ("", WHITE)]
    if state.enemy_hand is not None:
        lines += [(s, TEAM_COLORS["enemy"]) for s in
                  _side("ENEMY", state.enemy_hand, state.enemy_next_card, state.enemy_elixir)] + [("", WHITE)]
    lines += [(s, TEAM_COLORS["friendly"]) for s in _side("YOU", state.hand, state.next_card, state.elixir)]
    lines += [("", WHITE), ("pressure: " + ", ".join(f"{k} {v}" for k, v in state.tower_pressure.items()), WHITE),
              ("", WHITE)]
    lines += [(f"{e['time']:.1f}s {e['event']}", CYAN) for e in recent_events]
    lines += [(f"> {r}", YELLOW) for r in state.recommendations]
    panel = np.zeros((img.shape[0], PANEL_WIDTH, 3), np.uint8)
    y = 22
    for line, color in lines:
        for part in textwrap.wrap(line, 42, subsequent_indent="    ") or [""]:
            _text(panel, part, (10, y), color)
            y += 18
    return np.hstack([img, panel])


def draw_calibration(frame, ui, arena):
    """UI crops, arena box, river, bridges and tower patches, for checking settings.yaml against a real frame."""
    img = frame.copy()
    h, w = img.shape[:2]

    def box(b, color, label):
        p1, p2 = (round(b[0] * w), round(b[1] * h)), (round(b[2] * w), round(b[3] * h))
        cv2.rectangle(img, p1, p2, color, 2)
        _text(img, label, (p1[0] + 3, p1[1] + 14), color, 0.4)

    for team, boxes in ui.boxes.items():
        tag = "E" if team == "enemy" else ""
        for i, b in enumerate(boxes["hand"]):
            box(b, YELLOW, f"{tag}{i + 1}")
        box(boxes["next_card"], YELLOW, f"{tag}next")
        box(boxes["elixir"], MAGENTA, f"{tag}elixir")
    box((arena.left, arena.top, arena.right, arena.bottom), GREEN, "arena")
    cv2.line(img, arena.to_pixels(0, 0.5, img.shape), arena.to_pixels(1, 0.5, img.shape), CYAN, 2)
    for bx in arena.bridges_x:
        cv2.circle(img, arena.to_pixels(bx, 0.5, img.shape), 8, CYAN, 2)
    for name, (x, y) in arena.towers.items():
        cv2.circle(img, arena.to_pixels(x, y, img.shape), 6, GREEN, -1)
        _text(img, name, arena.to_pixels(x, y, img.shape), GREEN, 0.4)
    return img
