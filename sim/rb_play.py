"""royalebot-play (RoyaleBot 0.1.4) with one change: a unit whose card the bot's catalogue doesn't have is left out of
the network's view instead of stopping the bot. Live on Null's, a Hero / Evo card's extra unit (2026-11-29: card id
203000023, with the Graveyard deck's Hero Ice Wizard / Evo Knight / Evo Furnace) ended royalebot-play mid-battle.
Each unknown id is printed once.

    python -m sim.rb_play --bot runs/sim/ppo_w4/bot99 --serial 127.0.0.1:16416 [--dry-run]
"""
import sys

from royalebot import bridge
from royalebot.play import main

_entity = bridge.Bridge._entity
_unit_card = bridge.Bridge._unit_card
_unknown = set()
# Evo / Hero forms (Knight_EV1, IceWizardHero, IceWizardHeroFloatingCube, IceGolemiteHero) -> the base card the network
# trained on; a few evos spawn under the parent's id (Furnace_EV1 -> its Fire Spirits).
EVO_BASE = {"Furnace": "FirespiritHut"}


def base_name(name):
    if "FloatingCube" in name:  # the Hero Ice Wizard's cube is no Ice Wizard: left out (the ability isn't trained)
        return None
    for cut in ("_EV1", "_EV2", "Hero"):
        if cut in name:
            name = name.split(cut)[0]
    return EVO_BASE.get(name, name)


def unit_card_base(self, live_card_id):
    try:
        return _unit_card(self, live_card_id)
    except bridge.BridgeError:
        name = self.live.name_of(int(live_card_id))
        base = base_name(name) if name else None
        if base in self.card_id:
            return self.card_id[base]
        raise


bridge.Bridge._unit_card = unit_card_base


def entity_or_skip(self, u):
    try:
        return _entity(self, u)
    except bridge.BridgeError as e:
        key = (getattr(u, "name", None), (getattr(u, "extra", None) or {}).get("card_id"))
        if key not in _unknown:
            _unknown.add(key)
            print(f"skipping a unit the bot doesn't know: {key} ({e})", flush=True)
        return None


bridge.Bridge._entity = entity_or_skip

if __name__ == "__main__":
    sys.exit(main())
