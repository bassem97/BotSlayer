"""The simulator-trained network playing the real game: live eyes -> RoyaleSim BattleState -> network -> Play.

    python -m sim.live --check           # self-check: a made-up battle frame through the whole bridge
    python -m sim.live --video data/bot_matches/bot_20261011_005358.mp4   # the network on a recorded battle

RoyaleGym's observation builder turns any BattleState into the network's input, so the bridge only translates what
bot.eyes reads (bot.eyes.State) into one, from a fresh battle's state as the template (the six crown towers with
their engine positions and footprints):

- clock -> tick (20 a second; overtime after the 3,600 regulation ticks), elixir rate;
- our hand, next card, elixir, princess tower HP; their elixir (bot.elixir's count), their tower HP;
- every unit the detector saw -> an entity at its tile (engine subtiles, 18,000 a tile; our side is the engine's
  bottom), team, card id, and from the engine's card table: max HP (HP itself is not read: max), radius, flying,
  troop or building;
- the action mask is the engine's own (TileActionParser.action_mask), so the network only picks plays the game takes.

The network's action -> (slot, x, y) in the engine's frame (y from our back row) -> bot.brain's tile (y from the
enemy's back row) -> Play.
Not modelled: unit HP, spells in flight, deploy clocks, the real ~1.1 s tap-to-land delay (not in training either).
"""
import argparse
import json
import re

import numpy as np
import royalegym.protocol as P
import royalesim
from royalegym import make_env
from royaleimitate import replays as R

from bot.brain import COLS, ROWS, Play, base

TILE = 18_000  # engine subtiles a tile
TICKS = 20  # a second
REGULATION_S = 180
# Detector classes (wty-yy's dataset) whose name isn't an engine card's: spawned units count as the card that spawns
# them, evolutions as the card. Values are engine display names or names.
ALIASES = {"hog": "Hog Rider", "zappy": "zappies", "rascal-boy": "Rascals", "rascal-girl": "Rascals",
           "golemite": "Golem", "lava-pup": "Lava Hound", "phoenix-big": "Phoenix", "phoenix-small": "Phoenix",
           "phoenix-egg": "Phoenix", "elixir-golem-big": "Elixir Golem", "elixir-golem-mid": "Elixir Golem",
           "elixir-golem-small": "Elixir Golem", "goblin-brawler": "Goblin Demolisher", "goblin-ball": "Goblin Barrel",
           "royal-guardian": "Royal Recruits", "axe": "Executioner", "bomb": "Bomber"}


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


class Names:
    """Bot and detector names -> engine card ids, through the engine's card table (name and display name)."""

    def __init__(self, engine):
        self.info = {c.card_id: c for c in engine.cards()}
        table = royalesim.EMBEDDED_CARDS_JSON
        rows = (json.loads(table) if isinstance(table, str) else table)["cards"]
        display = {r["name"]: r["display_name"] for r in rows}
        self.ids = {}
        for c in self.info.values():
            for key in (c.name, display.get(c.name, c.name)):
                self.ids.setdefault(_norm(key), c.card_id)
        # RoyaleAPI's keys (kebab-case display names, like the detector's classes) -> engine names, the table the
        # replays use (sim.train adds the three it lacks): Magic Archer, Mother Witch, Royal Ghost, Zappies, ...
        by_name = {c.name: c.card_id for c in self.info.values()}
        for key, engine_name in R.CARD_NAMES.items():
            if engine_name in by_name:
                self.ids.setdefault(_norm(key), by_name[engine_name])

    def card(self, name):
        """A hand card's name ("Mini P.E.K.K.A", "Knight (Evo)") -> engine id, or EMPTY_CARD."""
        if not name:
            return P.EMPTY_CARD
        n = _norm(base(name))
        return self.ids.get(n, self.ids.get(n + "s", P.EMPTY_CARD))

    def unit(self, name):
        """A detector class ("mini-pekka", "knight-evolution", "golemite") -> engine id, or EMPTY_CARD."""
        name = ALIASES.get(name, name.removesuffix("-evolution"))
        n = _norm(name)
        return self.ids.get(n, self.ids.get(n + "s", P.EMPTY_CARD))


def tick_of(time_left, overtime):
    """Match clock (seconds left, overtime) -> engine tick; None when the clock wasn't read: the middle of the match."""
    if time_left is None:
        return 90 * TICKS
    if overtime:
        return REGULATION_S * TICKS + max(0, round((120 - time_left) * TICKS))
    return max(0, round((REGULATION_S - time_left) * TICKS))


def elixir_rate(time_left, overtime):
    if overtime:
        return 3 if time_left is not None and time_left <= 60 else 2
    return 2 if time_left is not None and time_left <= 60 else 1


def engine_xy(tile, team=0):
    """bot.brain tile (x, y from the enemy's back row) -> engine subtiles of its centre (our side at the bottom)."""
    x, y = tile
    return round(x) * TILE + TILE // 2, (ROWS - 1 - round(y)) * TILE + TILE // 2


class LiveBrain:
    """One per bot run: `new_battle()` at each battle's start, then `act(state)` every decision -> Play or None."""

    def __init__(self, actor_dir, deck=("Knight", "Archer", "Giant", "Minions", "Fireball", "Arrows", "MiniPekka",
                                        "Musketeer")):
        from royalelearn import Learner

        self.env = make_env(deck=list(deck))
        self.battle = R._battle_env(self.env)
        self.parser, self.builder = self.battle.action_parser, self.battle.obs_builder
        self.names = Names(self.battle.engine)
        # Our back row (engine y 0, bot row 31, behind the king tower): legal in the engine, but live the tap lands on
        # the king tower's base and the game drops nothing; the card stays selected (Null's, 2026-11-28: half the
        # network's opening picks, each retried until the moment passed). Never offered to the network.
        self.back_row = np.array([a > 0 and self.parser.decode(a)[2] == 0
                                  for a in range(self.parser.n_actions)])
        self.policy = Learner.load_policy(actor_dir, greedy=False) if actor_dir else None  # sampled: see sim.train
        self.lookahead = None  # sim.lookahead.Lookahead, set by SimBrain(lookahead=True)
        self.new_battle()

    def new_battle(self):
        self.env.reset(seed=0)
        self.template = self.battle.battle_state
        self.their_plays, self.their_counted = [], {}  # their deploys in order (engine card ids), per name counted
        self.fresh = True  # the builder's memory starts from the battle's first real frame (observation), not from
        # the template, whose hand is the simulator deck's: those cards would stay in own_deck all battle

    def check_deck(self, s):
        """The cards the builder's memory believes are our deck (names), after one frame: for the self-test."""
        self.observation(s)
        return {self.names.info[int(c)].name for c in np.flatnonzero(self.builder.memory[0].own_deck)}

    def battle_state(self, s):
        """bot.eyes.State (a battle frame) -> BattleState."""
        t = self.template
        towers = {e.team: {} for e in t.entities}
        for e in t.entities:
            if e.tower_slot >= 0:
                towers[e.team][e.tower_slot] = e
        # Their princess towers by where they stand: the screen's left one is at small engine x.
        left, right = P.TowerSlot.LEFT, P.TowerSlot.RIGHT
        theirs_by_side = {"enemy_left": min((towers[1][left], towers[1][right]), key=lambda e: e.x).tower_slot,
                          "enemy_right": max((towers[1][left], towers[1][right]), key=lambda e: e.x).tower_slot}
        ours_by_side = {"friendly_left": min((towers[0][left], towers[0][right]), key=lambda e: e.x).tower_slot,
                        "friendly_right": max((towers[0][left], towers[0][right]), key=lambda e: e.x).tower_slot}
        hp = {0: list(t.players[0].tower_hp), 1: list(t.players[1].tower_hp)}
        for key, slot in ours_by_side.items():
            if s.towers.get(key) == "destroyed":
                hp[0][slot] = 0
            elif key in s.our_hp:
                hp[0][slot] = int(s.our_hp[key])
        for key, slot in theirs_by_side.items():
            if s.towers.get(key) == "destroyed":
                hp[1][slot] = 0
            elif key in s.tower_hp:
                hp[1][slot] = int(s.tower_hp[key])
        entities = [e.__class__(**{**{f: getattr(e, f) for f in e.__struct_fields__}, "hp": hp[e.team][e.tower_slot]})
                    for e in t.entities if e.tower_slot >= 0 and hp[e.team][e.tower_slot] > 0]
        uid = 1000
        for u in s.units:
            card = self.names.unit(u.name)
            if card == P.EMPTY_CARD:
                continue
            info = self.names.info[card]
            x, y = engine_xy((u.x, u.y))
            building = info.card_kind == "BUILDING"
            kind = P.EntityKind.BUILDING if building else P.EntityKind.TROOP
            # A building's ground box (the engine's placement rules move taps off it): its footprint_tiles square
            # around its centre, a closed box in subtiles as the towers' are (king: 4 tiles, +-36,000).
            half = (info.footprint_tiles or 2) * TILE // 2
            footprint = (x - half, y - half, x + half, y + half) if building else None
            entities.append(P.EntityState(uid=uid, team=0 if u.ours else 1, kind=int(kind), card_id=card,
                                          tower_slot=-1, x=x, y=y, hp=info.hitpoints, max_hp=info.hitpoints,
                                          radius=info.radius, flying=bool(info.flying or u.air), deploy_ticks=0,
                                          footprint=footprint))
            uid += 1
        hand = [self.names.card(c) for c in (list(s.hand) + [None] * 4)[:4]]
        ours, theirs = t.players
        players = [
            P.PlayerState(team=0, elixir_milli=round((s.elixir or 0) * 1000), hand=hand,
                          next_card=self.names.card(s.next_card), crowns=sum(v == 0 for v in hp[1][1:]),
                          tower_hp=hp[0], tower_max_hp=list(ours.tower_max_hp),
                          king_active=hp[0][1] == 0 or hp[0][2] == 0),
            P.PlayerState(team=1, elixir_milli=round((s.their_elixir if s.their_elixir is not None else 5) * 1000),
                          hand=[P.EMPTY_CARD] * 4, next_card=P.EMPTY_CARD, crowns=sum(v == 0 for v in hp[0][1:]),
                          tower_hp=hp[1], tower_max_hp=list(theirs.tower_max_hp),
                          king_active=hp[1][1] == 0 or hp[1][2] == 0),
        ]
        return t.__class__(tick=tick_of(s.time_left, s.overtime), tick_ms=t.tick_ms, regular_ticks=t.regular_ticks,
                           overtime_ticks=t.overtime_ticks, elixir_rate=elixir_rate(s.time_left, s.overtime),
                           overtime=bool(s.overtime), players=players, entities=entities, game_over=False, winner=-1)

    def observation(self, s):
        state = self.last_state = self.battle_state(s)
        if self.fresh:
            self.builder.reset(state)
            self.fresh = False
        self._their_cards(s.their_cards or {})
        mask = self.parser.action_mask(state, 0).copy()
        mask[self.back_row] = 0
        obs = self.builder.build(state, 0, mask)
        # The builder counts their elixir from cards leaving their hand, which it never sees live (their hand is
        # hidden): it would hold them at 10 all battle, and a network told they always have 10 holds back (the
        # recorded battle: ~2% of decisions played against 3-7% in the simulator). The bot counts their elixir from
        # their deploy clocks (bot.elixir); that count goes in instead, on the builder's scale (elixir / 10).
        if s.their_elixir is not None:
            obs = dict(obs, vector=obs["vector"].copy())
            obs["vector"][self.builder.vector_offsets()["enemy_elixir"]] = min(10.0, s.their_elixir) / 10
        return obs, mask

    def _their_cards(self, named):
        """Their deploys as the bot names them ({name: count}, bot.elixir.TheirDeploys) into the builder's memory of
        them: it reads their plays off their hand, which is hidden live, so enemy_cards_seen, enemy_possible_hand (the
        8-card cycle rule) and enemy_plays would stay empty all battle. New deploys append in the order first seen."""
        for name, n in named.items():
            card = self.names.card(name)
            if card == P.EMPTY_CARD:
                card = self.names.unit(name)
            if card == P.EMPTY_CARD:
                continue
            self.their_plays += [card] * (n - self.their_counted.get(name, 0))
            self.their_counted[name] = max(n, self.their_counted.get(name, 0))
        mem = self.builder.memory[0]
        mem.foe_seen = np.zeros_like(mem.foe_seen)
        mem.foe_seen[self.their_plays] = True
        mem.foe_plays, mem.foe_recent = len(self.their_plays), list(self.their_plays)

    def act(self, s):
        """A battle frame -> the network's Play, or None to wait."""
        obs, _mask = self.observation(s)
        action = int(self.policy(obs))
        if action and self.lookahead:  # its pick against its next best and waiting, a few seconds on in a twin
            action = self.lookahead.choose(self.last_state, obs, action, self.their_plays)
        if action == 0:
            return None
        slot, x, y = self.parser.decode(action)
        # The parser's tiles are the engine's own frame: y from OUR back row (its mask allows Knights at y 8-13), the
        # opposite of bot.brain's rows; x runs the same way (our left princess tower is at small engine x).
        return Play(int(slot), (int(x), ROWS - 1 - int(y)))


class SimBrain:
    """The bot's brain interface (bot.loop: `decide(state, t)` -> Play or None, `new_battle(t)`) over LiveBrain. The
    network was trained deciding every 0.5 s (RoyaleGym's decision_ms), the loop looks every 0.1 s: it is asked at most
    every DECISION_S, else it would play several times as often as it learned to."""

    DECISION_S = 0.5
    LABEL = "sim"

    def __init__(self, actor_dir, lookahead=False):
        self.live = LiveBrain(actor_dir)
        if lookahead:
            from sim.lookahead import Lookahead

            self.live.lookahead = Lookahead(self.live.policy)
        self.asked = -1e9

    def new_battle(self, t):
        self.live.new_battle()
        self.asked = -1e9

    def decide(self, state, t):
        if t - self.asked < self.DECISION_S:
            return None
        self.asked = t
        return self.live.act(state)


def check():
    """The bridge end to end on a made-up battle frame: hand, elixir, towers, a unit each side."""
    from bot.eyes import State
    from bot.units import Unit

    brain = LiveBrain(None)
    s = State("battle", hand=["Knight", "Archers", "Giant", "Mini P.E.K.K.A"], next_card="Musketeer", elixir=7.0,
              units=[Unit("knight", 4, 24, True, False, False), Unit("hog", 14, 18, False, False, False)],
              towers={"enemy_left": "up", "enemy_right": "destroyed"}, tower_hp={"enemy_left": 1200},
              our_hp={"friendly_left": 2500}, time_left=95.0, overtime=False, their_elixir=3.0)
    state = brain.battle_state(s)
    assert state.players[0].hand == [brain.names.card(c) for c in s.hand] and P.EMPTY_CARD not in state.players[0].hand
    assert state.players[0].crowns == 1 and state.tick == 85 * TICKS
    troops = [e for e in state.entities if e.tower_slot < 0]
    assert {e.team for e in troops} == {0, 1} and len(troops) == 2, troops
    obs, mask = brain.observation(s)
    assert mask[0] == 1 and mask.sum() > 1, "waiting and some plays must be legal at 7 elixir"
    off = brain.builder.vector_offsets()
    assert obs["vector"][off["enemy_cards_seen"]].sum() == 0
    assert not (obs["action_mask"] * brain.back_row).any(), "the back row must never be offered live"
    s.their_cards = {"hog": 1, "Musketeer": 2}  # detector and card names both occur
    obs, _ = brain.observation(s)
    seen = obs["vector"][off["enemy_cards_seen"]]
    assert seen.sum() == 2 and seen[brain.names.card("Hog Rider")] == 1, "their deploys must reach the network"
    assert brain.builder.memory[0].foe_plays == 3
    print(f"ok: tick {state.tick}, {len(state.entities)} entities, {int(mask.sum())} legal actions, "
          f"obs {[(k, getattr(v, 'shape', None)) for k, v in obs.items()]}")


def on_video(video, model, settings="src/config/settings_bluestacks.yaml"):
    """A recorded bot battle (data/bot_matches/bot_*.mp4, 10 fps) through the live eyes and the network, asked every
    0.5 s; its picks beside what the bot really played (the battle's .jsonl). The network's picks are what it would
    have done in that moment: it doesn't see them happen (the video shows the recorded bot's plays)."""
    import json as _json
    from pathlib import Path

    import cv2

    from bot.loop import live_eyes
    from src.config import load_settings

    from bot.brain import load_cards
    from bot.elixir import OpponentElixir, TheirDeploys

    eyes = live_eyes(load_settings(settings))
    brain = SimBrain(model)
    brain.new_battle(0)
    their = TheirDeploys(OpponentElixir(load_cards()))  # their elixir from their deploy clocks, as bot.loop counts it
    their.new_battle(0)
    log = Path(video).with_suffix(".jsonl")
    played = [_json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    ours = sorted((r["t"], tuple(r["tile"])) for r in played)
    cap, frame_no, picks, frames = cv2.VideoCapture(str(video)), 0, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_no / 10
        state = eyes.read(frame, t)
        frame_no += 1
        if state.screen != "battle":
            continue
        frames += 1
        while ours and ours[0][0] <= t:  # the recorded bot's own plays: their clocks are ours, not theirs
            their.our_play(*ours.pop(0))
        their.look(t, state.clocks, state.units)
        state.their_elixir, state.their_cards = round(their.count.elixir, 2), dict(their.cards)
        play = brain.decide(state, t)
        if play:
            card = state.hand[play.slot] if play.slot < len(state.hand) else None
            picks.append((t, card, play.tile, state.elixir))
    rows = sorted([(t, "net", c, tile, e) for t, c, tile, e in picks]
                  + [(r["t"], "bot", r["card"], tuple(r["tile"]), r["elixir"]) for r in played])
    for t, who, card, tile, elixir in rows:
        print(f"{t:6.1f}s  {who}  {str(card):18} {str(tile):9} elixir {elixir if elixir is None else round(elixir, 1)}")
    print(f"battle frames {frames}; the network played {len(picks)} times, the bot {len(played)}; network cards: "
          f"{dict(__import__('collections').Counter(c for _, c, _, _ in picks))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--video", help="a recorded bot battle: compare the network's picks with the bot's")
    ap.add_argument("--model", default="runs/sim/clone_10k")
    args = ap.parse_args()
    if args.check:
        check()
    if args.video:
        on_video(args.video, args.model)
    assert COLS == 18 and ROWS == 32
