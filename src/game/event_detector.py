"""Turns per-frame readings (hand cards, tracks, towers) into discrete game events."""
import re

from src.vision.ui_regions import ArenaCalibration, tile_distance


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


class Hand:
    """One player's hand as read off the UI."""

    def __init__(self, stable_frames):
        self.stable_frames = stable_frames
        self.cards = [None] * 4
        self.next_card = None
        self.prev_next = None
        self._pending = [(None, 0)] * 5  # per slot: (candidate label, consecutive readings)

    def update(self, readings):
        """readings: 5 labels (4 hand slots + next card), None = unreadable. Returns [(card, slot)] played."""
        played = []
        for i, label in enumerate(readings):
            current = self.cards[i] if i < 4 else self.next_card
            if label is None or label == current:
                self._pending[i] = (None, 0)
                continue
            cand, n = self._pending[i]
            n = n + 1 if cand == label else 1
            self._pending[i] = (label, n)
            if n < self.stable_frames:  # animations and misreads flicker; only a steady reading changes a slot
                continue
            self._pending[i] = (None, 0)
            if i == 4:
                self.prev_next, self.next_card = self.next_card, label
                continue
            # A played card's slot is always refilled by the next card (which may have updated a frame earlier).
            # Any other change is a corrected misread, not a play.
            if current is not None and (self.next_card is None or label in (self.next_card, self.prev_next)):
                played.append((current, i + 1))
            self.cards[i] = label
        return played


class EventDetector:
    def __init__(self, cfg, towers, teams=("friendly",)):  # settings["events"], arena.towers, UIRegions.teams
        self.attack_range = cfg["tower_attack_range"]
        self.attack_cooldown = cfg["tower_attack_cooldown"]
        self.tower_pos = towers
        self.hands = {team: Hand(cfg["stable_frames"]) for team in teams}  # sides whose hand is on screen
        self._last_attack = {}
        self._destroyed = set()
        self.log = []

    def _emit(self, out, t, event, **details):
        e = {"time": round(t, 2), "event": event, **details}
        out.append(e)
        self.log.append(e)

    def on_hand(self, t, readings, team="friendly"):
        """readings: 5 labels (4 hand slots + next card) for `team`. Returns new card-played events."""
        out = []
        for card, slot in self.hands[team].update(readings):
            self._emit(out, t, f"{team}_played_{slug(card)}", team=team, card=card, slot=slot)
        return out

    def on_tracks(self, t, spawned, crossed, died, alive):
        out = []
        enemy_types = set()
        for tr in spawned:
            if tr.type == "spell_effect":
                self._emit(out, t, f"{tr.team}_cast_spell", team=tr.team, id=tr.id, x=round(tr.x, 3), y=round(tr.y, 3))
                continue
            self._emit(out, t, f"{tr.team}_troop_spawned", team=tr.team, id=tr.id, type=tr.type)
            if tr.team == "enemy" and "enemy" not in self.hands:
                enemy_types.add(tr.type)
        # Live battles hide the enemy hand: a new enemy unit group is then the only sign of a play (one event per
        # type per frame). Replays show it, and on_hand reports the exact card instead.
        # ponytail: units spawned by enemy buildings (Tombstone, Furnace) also count as plays.
        for unit_type in sorted(enemy_types):
            self._emit(out, t, f"enemy_played_{unit_type}", team="enemy", card=unit_type)
        for tr in crossed:
            self._emit(out, t, f"{tr.team}_crossed_bridge", team=tr.team, id=tr.id, type=tr.type,
                       lane=ArenaCalibration.lane(tr.x))
        for tr in died:
            if tr.type != "spell_effect":
                self._emit(out, t, f"{tr.team}_troop_died", team=tr.team, id=tr.id, type=tr.type)
        for tr in alive:
            for tower, pos in self.tower_pos.items():
                if tower.startswith(tr.team) or tower in self._destroyed or tr.type == "spell_effect":
                    continue
                if tile_distance((tr.x, tr.y), pos) <= self.attack_range and \
                        t - self._last_attack.get(tower, -1e9) >= self.attack_cooldown:
                    self._last_attack[tower] = t
                    self._emit(out, t, f"{tower.split('_')[0]}_tower_attacked", tower=tower, by=tr.id, type=tr.type)
        return out

    def on_towers(self, t, status, fell_at=None):
        """fell_at: tower -> when it actually fell, since status only flips after a confirmation delay."""
        out = []
        for tower, s in status.items():
            if s == "destroyed" and tower not in self._destroyed:
                self._destroyed.add(tower)
                self._emit(out, (fell_at or {}).get(tower, t), f"{tower.split('_')[0]}_tower_destroyed", tower=tower)
        return out
