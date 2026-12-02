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
EVO_BASE = {"Furnace": "FirespiritHut", "FireSpirits": "FirespiritHut", "Skeleton": "Skeletons"}
# Hero abilities' extra units (the Ice Wizard's cube, the Tombstone's dummies and monsters) are no card: left out
NOT_A_CARD = ("FloatingCube", "dummy", "_Monster")


def base_name(name):
    if not name or any(cut in name for cut in NOT_A_CARD):
        return None
    for cut in ("_EV1", "_EV2", "Hero"):
        if cut in name:
            name = name.split(cut)[0]
    return EVO_BASE.get(name, name)


def unit_card_base(self, live_card_id):
    """The live table has no names for Evo / Hero card ids (13000000 Knight_EV1, 203000023 IceWizardHero): fall back
    to the unit's own name, which entity_or_skip leaves on the bridge (2026-11-30: before this every Evo and Hero, ours
    and theirs, was invisible to the network for 10 matches)."""
    try:
        return _unit_card(self, live_card_id)
    except bridge.BridgeError:
        for name in (self.live.name_of(int(live_card_id)), getattr(self, "_unit_name", None)):
            base = base_name(name)
            if base in self.card_id:
                return self.card_id[base]
        raise


bridge.Bridge._unit_card = unit_card_base


def entity_or_skip(self, u):
    self._unit_name = getattr(u, "name", None)
    try:
        return _entity(self, u)
    except bridge.BridgeError as e:
        key = (getattr(u, "name", None), (getattr(u, "extra", None) or {}).get("card_id"))
        if key not in _unknown:
            _unknown.add(key)
            print(f"skipping a unit the bot doesn't know: {key} ({e})", flush=True)
        return None


bridge.Bridge._entity = entity_or_skip

# Our Evo cards (the Graveyard deck's; --evolved overrides). A bot trained with --evo-obs reads its own Evo charge from
# PlayerState.evo, which RoyaleBot 0.1.4 leaves empty: counted here from our plays, as the engine counts (measured
# 2026-11-30: a card starts at 0, each basic play adds 1, the play after `cycle` of them is evolved and resets it).
EVOLVED = ["Knight", "FirespiritHut"]
_to_state = bridge.Bridge.to_state


def evo_step(counts, prev, hand):
    """counts {card: [plays since its last evolved play, cycle]} after the hand went from `prev` to `hand` (a slot
    that changed card had its card played)."""
    for was, now in zip(prev or (), hand):
        if was != now and was in counts:
            n, cycle = counts[was]
            counts[was][0] = 0 if n >= cycle else n + 1
    return counts


DUMP = None  # --dump FILE: the raw frames of the battle (every 10th, and every one a unit or spell appears in)


def dump(frame):
    import msgspec

    seen = getattr(dump, "seen", set())
    new = {u.uid for u in frame.units} | {(s.name, s.x, s.y) for s in frame.spells}
    if frame.tick % 10 == 0 or new - seen or frame.game_over:
        with open(DUMP, "ab") as f:
            f.write(msgspec.json.encode(frame) + b"\n")
    dump.seen = new


def to_state_evo(self, frame):
    if DUMP:
        dump(frame)
    state = _to_state(self, frame)
    if self.team is None:
        return state
    me = state.players[self.team]
    if getattr(self, "_evo", None) is None or frame.tick < self._evo_tick - 100:  # a new battle
        self._evo = {self.card_id[n]: [0, int(getattr(self.cards[self.card_id[n]], "evo_cycle", 0) or 2)]
                     for n in EVOLVED if n in self.card_id}
        self._evo_hand = None
    self._evo_tick = frame.tick
    evo_step(self._evo, self._evo_hand, me.hand)
    self._evo_hand = list(me.hand)
    import msgspec

    state.players[self.team] = msgspec.structs.replace(
        me, evo=[[c, n, int(n >= cycle), cycle] for c, (n, cycle) in self._evo.items()])
    self._state = state
    troops = [e for e in state.entities if e.tower_slot < 0]
    if frame.tick - getattr(self, "_shown", -10**9) > 1200 and len(troops) >= 3:  # what the link tells of units
        self._shown = frame.tick
        print("units: " + ", ".join(f"{self.cards[e.card_id].name} t{e.team} hp {e.hp}/{e.max_hp} deploy "
                                    f"{e.deploy_ticks} stun {e.stun_ticks}" for e in troops[:6]), flush=True)
    return state


bridge.Bridge.to_state = to_state_evo

# --look: each play the network wants is checked against its next best and waiting in a twin of the battle
# (sim.lookahead: 0.4 s a play; simulator 2026-12-01, bot_v2 against Pekka bridge and bridge spam). The twin plays us
# as blue (team 0): seated red, the battle is turned half a turn first.
LOOK = False
_init = bridge.Bridge.__init__


def mirrored(state):
    """Team 1's battle as team 0's: every point turned half a turn about the arena's centre, the teams swapped."""
    import msgspec

    W, H = bridge.ARENA_W, bridge.ARENA_H
    rep = msgspec.structs.replace
    ents = [rep(e, team=1 - e.team, x=W - e.x, y=H - e.y,
                footprint=None if e.footprint is None else (W - e.footprint[2], H - e.footprint[3],
                                                            W - e.footprint[0], H - e.footprint[1]))
            for e in state.entities]
    return rep(state, entities=ents, players=[rep(p, team=1 - p.team) for p in reversed(state.players)])


def their_plays(builder, team):
    """The cards they've shown, oldest first, their last plays last (what sim.lookahead guesses their hand from)."""
    import numpy as np

    mem = builder.memory[team]  # a seat's own memory: foe_seen is what it has seen of the other seat
    recent = [int(c) for c in mem.foe_recent]
    return [int(c) for c in np.flatnonzero(mem.foe_seen) if c not in recent] + recent


def init_look(self, bot_dir, **kw):
    _init(self, bot_dir, **kw)
    if not LOOK:
        return
    import time

    from royalelearn import Learner

    from sim.lookahead import Lookahead

    look, plain = Lookahead(Learner.load_policy(str(bot_dir), greedy=False)), self.bot

    def bot(obs):
        first = int(plain(obs))
        if not first or getattr(self, "_state", None) is None:
            return first
        st = self._state if self.team == 0 else mirrored(self._state)
        t = time.time()
        action = look.choose(st, obs, first, their_plays(self.builder, self.team))
        print(f"lookahead: {first} -> {action} ({time.time() - t:.2f} s)", flush=True)
        return action

    self.bot = bot


bridge.Bridge.__init__ = init_look


def check():
    k, f = 0, 103  # Knight, Furnace: cycle 2 each
    c = {k: [0, 2], f: [0, 2]}
    for hand in ([k, 1, 2, 3], [4, 1, 2, 3], [4, 1, k, 3], [4, 1, 5, 3]):  # Knight played twice
        evo_step(c, getattr(check, "prev", None), hand)
        check.prev = hand
    assert c[k] == [2, 2] and c[f] == [0, 2], c  # charged: the next Knight comes out evolved
    evo_step(c, [4, 1, 5, 3], [k, 1, 5, 3])
    evo_step(c, [k, 1, 5, 3], [6, 1, 5, 3])  # the evolved play
    assert c[k] == [0, 2], c
    for name, base in (("Knight_EV1", "Knight"), ("IceWizardHero", "IceWizard"), ("Furnace_EV1", "FirespiritHut"),
                       ("FireSpirits", "FirespiritHut"), ("IceWizardHeroFloatingCube", None),
                       ("TombstoneHero_visual_dummy", None), ("MegaKnight_EV1", "MegaKnight"), ("Skeleton_EV1", "Skeletons"), (None, None)):
        assert base_name(name) == base, (name, base_name(name))


if __name__ == "__main__":
    check()
    if "--evolved" in sys.argv:  # ours, not royalebot-play's: taken out before its parser sees it
        i = sys.argv.index("--evolved")
        EVOLVED[:] = [n for n in sys.argv[i + 1].split(",") if n]
        del sys.argv[i:i + 2]
    if "--dump" in sys.argv:
        i = sys.argv.index("--dump")
        DUMP = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        from royalebot import link as _link

        _hs = _link.GameLink.handshake

        def handshake(self):
            hello = _hs(self)
            import json

            with open(DUMP + ".hello.json", "w", encoding="utf-8") as f:
                json.dump(hello, f, default=repr, indent=1)
            return hello

        _link.GameLink.handshake = handshake
    if "--look" in sys.argv:
        LOOK = True
        sys.argv.remove("--look")
    sys.exit(main())
