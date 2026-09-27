"""Reconstructed game state for one analysed frame."""
from dataclasses import asdict, dataclass, field


@dataclass(kw_only=True)
class GameState:
    timestamp: float
    hand: list  # 4 card names (None = unreadable)
    next_card: str | None
    elixir: float | None
    enemy_hand: list | None = None  # opponent's panel: replays only, None for live battles
    enemy_next_card: str | None = None
    enemy_elixir: float | None = None
    friendly_units: list  # [{"id", "type", "team", "x", "y", "lane", "bbox"}] arena-normalized
    enemy_units: list
    towers: dict  # tower name -> "unknown" | "up" | "destroyed"
    tower_pressure: dict = field(default_factory=dict)  # lane -> none/low/medium/high (threat to our towers)
    events: list = field(default_factory=list)  # events that fired on this frame
    recommendations: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)
