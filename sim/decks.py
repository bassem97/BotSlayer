"""Which deck does the network play best? Every deck against every other, the same network on both seats, in the
simulator; each deck's win rate against the field. Base forms only (no Evo / Hero: the engine needs hero buttons).

    python -m sim.decks --model runs/sim/ppo_w4 --games 10
"""
import argparse
import itertools

from royalegym import make_env
from royaleimitate import replays as R
from royalelearn import Learner

DECKS = {  # engine card names (Ice Golem is IceGolemite, Furnace FirespiritHut, Barbarian Barrel BarbLog)
    "hog 2.6": ["HogRider", "Musketeer", "Cannon", "IceGolemite", "Skeletons", "IceSpirits", "Fireball", "Log"],
    "log bait": ["GoblinBarrel", "Princess", "Knight", "GoblinGang", "InfernoTower", "Rocket", "Log", "IceSpirits"],
    "giant": ["Knight", "Archer", "Giant", "Minions", "Fireball", "Arrows", "MiniPekka", "Musketeer"],
    "golem": ["Golem", "BabyDragon", "MegaMinion", "Lightning", "Tornado", "Zap", "ElectroDragon", "Bats"],
    "x-bow": ["Xbow", "Tesla", "Archer", "Knight", "IceSpirits", "Skeletons", "Fireball", "Log"],
    "lava": ["LavaHound", "Balloon", "MegaMinion", "SkeletonDragons", "Fireball", "Zap", "InfernoDragon", "Tombstone"],
    "royal giant": ["RoyalGiant", "Fisherman", "Hunter", "Lightning", "Log", "ElectroSpirit", "Skeletons", "MegaMinion"],
    "pekka bridge": ["Pekka", "BattleRam", "ElectroWizard", "Ghost", "Poison", "Zap", "Minions", "DarkPrince"],
    "miner control": ["Miner", "Poison", "Valkyrie", "Musketeer", "Bats", "IceSpirits", "Log", "InfernoTower"],
    "user graveyard": ["Graveyard", "Poison", "GoblinHut", "FirespiritHut", "IceWizard", "Knight", "BarbLog",
                       "Skeletons"],
    "user pekka": ["Assassin", "BattleRam", "ElectroWizard", "Fireball", "Miner", "Pekka", "Ghost", "Zap"],  # Bandit
    "mega knight": ["MegaKnight", "Miner", "Bats", "Zap", "Fireball", "Wallbreakers", "GoblinGang", "Musketeer"],
}

# The Evo forms opponents bring (each live player has two Evo slots; Null's opponents play Evo Mega Knight, Evo
# Electro Giant, Evo Pekka...): two of each deck's evolvable cards (engine evo_cycle > 0), win condition first.
FIELD_EVOS = {
    "hog 2.6": ["Cannon", "Skeletons"], "log bait": ["GoblinBarrel", "Knight"], "giant": ["Knight", "Musketeer"],
    "golem": ["BabyDragon", "ElectroDragon"], "x-bow": ["Tesla", "Knight"], "lava": ["InfernoDragon", "Zap"],
    "royal giant": ["RoyalGiant", "Hunter"], "pekka bridge": ["Pekka", "BattleRam"],
    "miner control": ["Valkyrie", "Musketeer"], "user graveyard": ["Knight", "FirespiritHut"],
    "user pekka": ["Pekka", "BattleRam"], "mega knight": ["MegaKnight", "Wallbreakers"],
    "bridge spam": ["BattleRam", "RageBarbarian"],
}

# Field decks only a run that names them (sim.ppo --weight) plays against: DECKS builds every run's field, and a new
# deck there would change a running run's config (its identity: the resume is refused).
EXTRA_DECKS = {  # the 2026-12 bridge spam meta: Lumberjack is RageBarbarian, Bandit Assassin, Heal Spirit Heal; the
    # Hero Electro Wizard plays plain (a Hero adds ability buttons to the action space)
    "bridge spam": ["GiantSkeleton", "BattleRam", "RageBarbarian", "Heal", "Assassin", "Arrows", "FirespiritHut",
                    "ElectroWizard"],
}


def play(bot, blue, red, seed):
    """One battle, the network on both seats -> the winning seat (0 blue, 1 red) or -1 for a draw."""
    env = make_env(deck=[blue, red])
    obs, _ = env.reset(seed=seed)
    while env.agents:
        obs, *_ = env.step({a: int(bot(obs[a])) for a in env.agents})
    return R._battle_env(env).battle_state.winner


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="runs/sim/ppo_w4")
    ap.add_argument("--games", type=int, default=10, help="games per pair of decks, half with each deck blue")
    args = ap.parse_args()
    bot = Learner.load_policy(args.model, greedy=False)
    won, played = {d: 0.0 for d in DECKS}, {d: 0 for d in DECKS}
    for a, b in itertools.combinations(DECKS, 2):
        score = 0.0  # deck a's
        for g in range(args.games):
            first, second = (a, b) if g % 2 == 0 else (b, a)
            w = play(bot, DECKS[first], DECKS[second], seed=g // 2)
            score += 0.5 if w == -1 else float((w == 0) == (first == a))
        won[a] += score
        won[b] += args.games - score
        played[a] += args.games
        played[b] += args.games
        print(f"{a} vs {b}: {score:g}-{args.games - score:g}", flush=True)
    print("\nwin rate against the field:")
    for d in sorted(DECKS, key=lambda d: -won[d] / played[d]):
        print(f"  {won[d] / played[d]:5.0%}  {d}")


if __name__ == "__main__":
    main()
