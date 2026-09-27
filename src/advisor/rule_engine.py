"""Tactical recommendations from the reconstructed state. Rules run in priority order."""
from src.vision.ui_regions import tile_distance

SUPPORT = ("mini_tank", "air", "swarm")


class RuleEngine:
    def __init__(self, cfg):  # settings["advisor"]
        self.small_spells = {s.lower() for s in cfg["small_spells"]}
        self.big_spells = {s.lower() for s in cfg["big_spells"]}
        self.rules = [self.heavy_pressure, self.tank_at_bridge, self.swarm_spell, self.big_spell,
                      self.low_elixir, self.full_elixir]

    def evaluate(self, state):
        return [r for rule in self.rules if (r := rule(state))]

    def heavy_pressure(self, s):
        lanes = [lane for lane, p in s.tower_pressure.items() if p == "high"]
        return f"Heavy pressure on {' and '.join(lanes)}: defend now" if lanes else None

    def tank_at_bridge(self, s):
        tank = next((u for u in s.enemy_units if u["type"] == "tank" and abs(u["y"] - 0.5) <= 0.1), None)
        return f"Enemy tank at {tank['lane']} bridge: defend with a tank or building" if tank else None

    def swarm_spell(self, s):
        spell = self._in_hand(s, self.small_spells)
        swarm = next((u for u in s.enemy_units if u["type"] == "swarm" and u["y"] > 0.5), None)
        return f"{spell} the swarm in {swarm['lane']} lane" if spell and swarm else None

    def big_spell(self, s):
        spell = self._in_hand(s, self.big_spells)
        targets = [u for u in s.enemy_units if u["type"] in SUPPORT]
        if not spell or not targets:
            return None
        for a in targets:  # a cluster = 2+ support units within 2.5 tiles
            if sum(tile_distance((a["x"], a["y"]), (b["x"], b["y"])) <= 2.5 for b in targets) >= 2:
                return f"{spell} the {a['lane']} cluster"
        return f"Hold {spell}: no cluster worth it"

    def low_elixir(self, s):
        return "Wait: elixir below 3" if s.elixir is not None and s.elixir < 3 else None

    def full_elixir(self, s):
        return "Elixir full: play a card" if s.elixir is not None and s.elixir >= 9.5 else None

    @staticmethod
    def _in_hand(s, names):
        return next((c for c in s.hand if c and c.lower() in names), None)
