"""Per-track memory: team (fixed at spawn), position, lifetime. Reports spawns, river crossings and deaths."""
from dataclasses import dataclass

from src.vision.ui_regions import ArenaCalibration


@dataclass
class Track:
    id: int
    type: str
    team: str
    x: float
    y: float
    bbox: tuple  # arena-normalized x1, y1, x2, y2
    first_seen: float
    last_seen: float
    crossed: bool = False

    def to_dict(self):
        return {"id": self.id, "type": self.type, "team": self.team, "x": round(self.x, 3), "y": round(self.y, 3),
                "lane": ArenaCalibration.lane(self.x), "bbox": [round(v, 3) for v in self.bbox]}


def team_for(unit_type, y):
    """Troops spawn on their owner's half; spells land on the opponent's half."""
    # ponytail: side rule only. Wrong for a friendly troop dropped into the enemy pocket after a tower falls and
    # for a defensive spell on your own half; upgrade by matching spawns to friendly card-played events.
    side = ArenaCalibration.side(y)
    if unit_type == "spell_effect":
        return "enemy" if side == "friendly" else "friendly"
    return side


class StateTracker:
    def __init__(self, lost_seconds=1.0):
        self.lost_seconds = lost_seconds
        self.tracks = {}  # id -> Track, alive only

    def update(self, t, observations):
        """observations: [(track_id, type, x, y, bbox)] in arena coords -> (spawned, crossed, died) Track lists."""
        spawned, crossed, died = [], [], []
        for tid, unit_type, x, y, bbox in observations:
            tr = self.tracks.get(tid)
            if tr is None:
                tr = self.tracks[tid] = Track(tid, unit_type, team_for(unit_type, y), x, y, bbox, t, t)
                spawned.append(tr)
                continue
            # Crossing = entering the opponent's half. Flag it once so jitter on the river line doesn't repeat it.
            if not tr.crossed and ArenaCalibration.side(y) != tr.team and ArenaCalibration.side(tr.y) == tr.team:
                tr.crossed = True
                crossed.append(tr)
            tr.x, tr.y, tr.bbox, tr.last_seen = x, y, bbox, t
        for tid in [tid for tid, tr in self.tracks.items() if t - tr.last_seen > self.lost_seconds]:
            died.append(self.tracks.pop(tid))
        return spawned, crossed, died
