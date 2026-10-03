"""Every card's numbers at every level -> bot/card_levels.json (bot.brain.card_level reads it).

    python -m recording.card_levels       # fetches RoyaleAPI's game data, writes the file

Troops and buildings: hitpoints from Deck Shop's level-11 table (HP_AT_11: current) scaled by rarity, else the game's
own per-level ones, and damage per level (RoyaleAPI cr-api-data, cards_stats.json: each character's
hitpoints_per_level, and damage_per_level or its projectile's; damage may predate a balance change). Spells: today's
level-11 damage and crown tower damage (Deck Shop, deckshop.pro/card/damage, 2026-10-03: after the June 2026 cut to spells' tower damage, which
RoyaleAPI's file predates), scaled to each level by the game's per-level multipliers (rarities.json). A card's first
level is its rarity's (Common 1, Rare 3, Epic 6, Legendary 9, Champion 11). The check: Fireball at level 3 on a crown
tower comes out at 75, as measured on the server (the bot's Fireball and Arrows are level 3).
"""
import json
import urllib.request
from pathlib import Path

DATA = "https://royaleapi.github.io/cr-api-data/json/"
OUT = Path("bot/card_levels.json")
FIRST = {"Common": 1, "Rare": 3, "Epic": 6, "Legendary": 9, "Champion": 11}
# Deck Shop, friendly level 11, 2026-10-03: spell -> (damage, crown tower damage); None: none or not one number.
SPELLS_AT_11 = {"Fireball": (688, 159), "Arrows": (366, 93), "Zap": (192, 58), "The Log": (268, 41),
                "Poison": (736, 184), "Lightning": (1057, 286), "Rocket": (1484, 371), "Earthquake": (None, 159),
                "Giant Snowball": (179, 54), "Tornado": (84, 27), "Freeze": (148, 45), "Goblin Curse": (210, 42),
                "Void": (2088, 291), "Rage": (179, 54), "Vines": (306, 56), "Royal Delivery": (384, None),
                "Barbarian Barrel": (232, None)}

# Deck Shop, deckshop.pro/card/hitpoints, friendly level 11, 2026-10-03 (per unit; buildings their own): current
# numbers, where RoyaleAPI's file predates balance changes (Barbarians 670 there, 716 here).
HP_AT_11 = {"Skeletons": 81, "Bats": 81, "Suspicious Bush": 81, "Spear Goblins": 133, "Goblins": 202,
            "Electro Spirit": 217, "Fire Spirit": 217, "Ice Spirit": 217, "Heal Spirit": 217, "Minions": 230,
            "Dart Goblin": 261, "Princess": 261, "Bomber": 304, "Archers": 304, "Firecracker": 304,
            "Wall Breakers": 330, "Royal Recruits": 547, "Dark Prince": 1200, "Elixir Golem": 1569, "X-Bow": 1600,
            "Balloon": 1676, "Hog Rider": 1697, "Inferno Tower": 1748, "Knight": 1766, "Ram Rider": 1766,
            "Ronin": 1779, "Golden Knight": 1799, "Cannon Cart": 1809, "Minion Giant": 1817, "Valkyrie": 1907,
            "Battle Healer": 1920, "Prince": 1920, "Bowler": 2081, "Monk": 2214, "Mighty Miner": 2250,
            "Goblin Machine": 2265, "Skeleton King": 2298, "Boss Bandit": 2624, "Rune Giant": 2816,
            "Goblin Giant": 3110, "Royal Giant": 3164, "Giant Skeleton": 3361, "Lava Hound": 3581, "P.E.K.K.A": 3760,
            "Electro Giant": 3952, "Giant": 3968, "Mega Knight": 3993, "Golem": 5120, "Tombstone": 529,
            "Zappies": 529, "Magic Archer": 529, "Mother Witch": 529, "Skeleton Barrel": 532,
            "Skeleton Dragons": 560, "Flying Machine": 614, "Ice Wizard": 688, "Guards": 81, "Little Prince": 698,
            "Electro Wizard": 714, "Barbarians": 716, "Musketeer": 721, "Wizard": 755, "Goblin Cage": 780,
            "Cannon": 824, "Mega Minion": 837, "Royal Hogs": 837, "Witch": 839, "Fisherman": 870,
            "Three Musketeers": 883, "Hunter": 885, "Berserker": 896, "Furnace": 896, "Bandit": 906,
            "Night Witch": 906, "Battle Ram": 967, "Archer Queen": 1000, "Elixir Collector": 1070,
            "Spirit Empress": 1121, "Baby Dragon": 1152, "Barbarian Hut": 1164, "Goblin Hut": 1180, "Tesla": 1182,
            "Miner": 1210, "Royal Ghost": 1210, "Ice Golem": 1228, "Executioner": 1280, "Lumberjack": 1282,
            "Inferno Dragon": 1295, "Goblin Demolisher": 1300, "Goblin Drill": 1313, "Elite Barbarians": 1341,
            "Bomb Tower": 1356, "Mortar": 1369, "Mini P.E.K.K.A": 1392, "Sparky": 1451, "Electro Dragon": 1049,
            "Phoenix": 1052}


def fetch(name):
    with urllib.request.urlopen(DATA + name, timeout=60) as r:
        return json.load(r)


def per_level(values, first):
    return {str(first + i): v for i, v in enumerate(values or [])}


def scaled(at_11, mult, first):
    """A level-11 number -> {level: number} by the rarity's per-level multipliers (their index 0 is `first`)."""
    if at_11 is None or 11 - first >= len(mult):
        return {}
    return {str(first + i): round(at_11 * m / mult[11 - first]) for i, m in enumerate(mult)}


def build(cards, stats, rarities):
    chars = {c["name"]: c for c in stats["characters"]}
    proj = {p["name"]: p for p in stats["projectile"]}
    entries = {e["name"]: e for k in ("troop", "building", "spell") for e in stats[k]}
    mults = {r["name"]: r["power_level_multiplier"] for r in rarities}
    out = {}
    for c in cards:
        first, entry = FIRST.get(c["rarity"], 1), entries.get(c["sc_key"], {})
        card = {"elixir": c["elixir"], "type": c["type"], "rarity": c["rarity"], "first_level": first}
        if c["name"] in SPELLS_AT_11:
            dmg, tower = SPELLS_AT_11[c["name"]]
            card.update(damage=scaled(dmg, mults[c["rarity"]], first), tower_damage=scaled(tower, mults[c["rarity"]],
                                                                                          first))
        unit = chars.get(entry.get("summon_character") or c["sc_key"])
        if unit:
            hit = unit.get("damage_per_level") or proj.get(unit.get("projectile") or "", {}).get("damage_per_level")
            card.update(unit=unit["name"], units=entry.get("summon_number") or 1,
                        hp=per_level(unit.get("hitpoints_per_level"), first), damage=per_level(hit, first))
        if c["name"] in HP_AT_11:  # the current number wins, scaled by rarity; a card RoyaleAPI lacks: level 11 only
            card["hp"] = scaled(HP_AT_11[c["name"]], mults[c["rarity"]], first)
        out[c["name"]] = card
    for name, hp in HP_AT_11.items():
        out.setdefault(name, {"hp": {"11": hp}})
    return out


def main():
    data = build(fetch("cards.json"), fetch("cards_stats.json"), fetch("rarities.json"))
    OUT.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(data)} cards -> {OUT}")


if __name__ == "__main__":
    main()
