"""The live battle rebuilt in crforge, tick for tick, so a crforge-trained bot reads exactly the observation it trained
on. Null's game link streams both players' hands, decks and cycles, every unit and spell: each play shows as a card
leaving a hand on the tick it runs, and its unit or spell shows where it landed. The twin is a crforge LiveBattle
started with both real decks dealt in the real order (the shuffle is worked backwards: any seed, the deck arranged so
it deals what the game dealt) and given each play 20 ticks before it ran (crforge's play delay). A new play is
back-dated, so the battle is rebuilt from tick 0 with every play so far (deterministic; ~0.1 s).

Not known to it: the game's seed (random spawns such as Graveyard's skeletons drift) and an opponent's Evo / Hero slot
until that card is first played (then the slot is set and the battle rebuilt).

    python -m sim.cr_live --check out/frames_1.jsonl     # rebuild a recorded live battle, compare with the real one
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

CRFORGE = Path(__file__).resolve().parents[2] / "crforge"
INSTALL = str(CRFORGE / "env/build/install/env")
TABLES = str(Path.home() / ".crforge/tables/16.635.93")
os.environ["JAVA_HOME"] = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"  # this PC's names Java 17
LEVEL, DELAY, TILE, RETRY = 16, 20, 1000, 40  # Null's ladder levels; crforge's play delay (ticks); game units a tile
W, H = 18 * TILE, 32 * TILE
# A unit or spell that a play's card makes appear later or by itself: never where the play landed
CHILDREN = ("FireSpirits", "SpearGoblin", "_AEO", "Fireworks", "_Dummy", "FloatingCube", "Golemite", "Bat")


SPARE = 1_000_000  # hit points a twin's tower holds over the game's (Twin._set_towers)


def to_world(seat, x, y):
    """A point of a seat's frame (crforge docs/environment.md, "The seat's frame": seat 0's is the battle's mirrored
    along the width, seat 1's mirrored along the length) -> the battle's own, which the game link speaks. Its own
    inverse. 2026-12-01: sim.cr_play took seat 0's frame for the battle's and turned seat 1's half a turn, so every
    live play of a crforge bot landed on the other lane."""
    return (W - x, y) if seat == 0 else (x, H - y)


def base(name):
    for cut in ("_EV1", "_EV2", "Hero", "_rework", "_Rework"):
        name = name.split(cut)[0]
    return {"Furnace": "FirespiritHut", "Skeleton": "Skeletons", "Barbarian": "BarbLog"}.get(name, name)


def form(name):
    """The slot flag a unit's name shows: 1 an Evo, 2 a Hero, 0 neither."""
    return 1 if "_EV" in name else 2 if "Hero" in name else 0


class Twin:
    def __init__(self):
        import jpype
        from crforge_env import VectorBattle

        self.v = VectorBattle(1, 1, install=INSTALL, tables=TABLES)  # starts the JVM; its schema and vocabulary
        self.s, self.names = self.v.schema, self.v.metadata["vocabulary"]["names"]
        J = jpype.JClass
        tables = J("org.crforge.core.battle.data.GameTables").load(
            J("java.nio.file.Path").of(TABLES, jpype.JArray(jpype.JString)(0)))
        self.lb = J("org.crforge.env.LiveBattle")(tables, J("org.crforge.env.Vocabulary")(tables),
                                                  J("org.crforge.env.EnvConfig")(5, LEVEL, LEVEL, 0, None,
                                                                                 J("org.crforge.env.Schema").MASK_VERSION,
                                                                                 "Arena1"))  # a replay names one
        self.jpype = jpype
        self._fork, self._bar = None, None  # fork_into's handles
        self.elixir = None  # the game's, each side, in the simulator's ten-thousandths (Follower.feed)
        self.plays = []  # (give tick, side, card, x, y)
        self.slots = [[0] * 8, [0] * 8]
        self.order = None  # each side's 8 cards in the order the game dealt them
        self.seed, self.decks, self.desync = 1, None, 0
        self.ids = {n: i for i, n in enumerate(self.names)}
        # (tick, {(side, x, y): (hp, max hp)}, [(uid, side, name, x, y, hp, max hp)]): the game's own towers and
        # troops, set in the twin as it passes
        self.log = []
        self.unsynced, self.unplaceable = False, set()

    # -- the deal ---------------------------------------------------------------------------------------------------
    def _reset(self, decks):
        j = self.jpype
        self.lb.reset(self.seed, j.java.util.ArrayList(decks[0]), j.java.util.ArrayList(decks[1]),
                      j.JArray(j.JInt)(self.slots[0]), j.JArray(j.JInt)(self.slots[1]))
        self.n = 0
        self.given = set()
        self.li, self.towers_j = 0, None
        self.odd, self.listed = (set(), set()), set()  # _set_troops: not matched at the last frame; kinds listed

    def dealt(self, side):
        """Deck indices in dealt order: the hand slots, then the queue."""
        h = self.lb.battle().getMatch().side(side).getHand()
        return [int(i) for i in h.slots()] + [int(i) for i in h.queue()]

    def hand(self, side):
        h = self.lb.battle().getMatch().side(side).getHand()
        return [self.decks[side][int(i)] if int(i) >= 0 else None for i in h.slots()]

    def start(self, order, slots):
        """order[side]: the 8 cards as the game dealt them (hand, next, cycle); slots[side][k]: card order[side][k]'s
        slot flag. Arranges each deck so this seed deals exactly that order."""
        self.order, self.plays, self.log = [list(o) for o in order], [], []
        self.unmodelled = set()
        for self.seed in range(1, 13):  # a seed whose arranging does not settle: the next one's shuffle may
            self.decks = [list(o) for o in order]
            self._flags(slots)
            self._reset(self.decks)
            for _ in range(8):  # the deal depends on where the Evo / Hero slots sit too: arrange until it settles
                for side in (0, 1):
                    perm = self.dealt(side)  # deck index dealt j-th
                    deck = [None] * 8
                    for j, idx in enumerate(perm):
                        deck[idx] = self.order[side][j]
                    self.decks[side] = deck
                self._flags(slots)
                self._reset(self.decks)
                if all([self.decks[s][i] for i in self.dealt(s)] == self.order[s] for s in (0, 1)):
                    return
        raise AssertionError("deal not matched")

    def _flags(self, slots):
        """slots: {side: {card: flag}} -> the decks' slot flags by deck index."""
        self.flag = slots
        self.slots = [[slots[s].get(c, 0) for c in self.decks[s]] for s in (0, 1)]

    def set_flag(self, side, card, flag):
        if flag and self.flag[side].get(card) != flag:
            self.flag[side][card] = flag
            self._flags(self.flag)
            return True
        return False

    # -- the battle -------------------------------------------------------------------------------------------------
    def rebuild(self, tick):
        self._reset(self.decks)
        self.advance(tick)

    def _reset_given(self):
        self.given = set()

    def advance(self, tick):
        """Steps to `tick`, giving each play from its tick on: one whose card isn't in the hand yet or that the bar
        can't pay is tried again each tick, up to RETRY ticks (a play's tick is read from frames to within a few
        ticks), then dropped and counted in `desync`."""
        while self.n < tick and not self.lb.done():
            for k, (t, side, card, x, y) in enumerate(sorted(self.plays)):
                if k in self.given or t > self.n:
                    continue
                hand = self.hand(side)
                if card in hand:
                    try:
                        g = self.lb.play(side, hand.index(card), int(x), int(y), f"p{side}_{t}_{card}")
                    except Exception as err:  # a play crforge does not model (a Mirror case, live 2026-12-02): dropped
                        if k not in self.unmodelled:
                            self.unmodelled.add(k)
                            print(f"twin: {card} at tick {t} dropped: {str(err).splitlines()[0][:160]}", flush=True)
                        self.given.add(k)
                        self.desync += 1
                        continue
                    if str(g.refusal()) == "NONE":
                        self.given.add(k)
                        continue
                if self.n > t + RETRY:
                    self.given.add(k)
                    self.desync += 1
            self.lb.step()
            self.n += 1
            while self.li < len(self.log) and self.log[self.li][0] <= self.n:
                self._set_towers(self.log[self.li][1])
                self._set_troops(self.log[self.li][2])
                self.li += 1

    def _set_towers(self, real):
        """The twin's towers follow the game's. The twin's fights are not the game's (its seed, the levels of the other
        side's cards, a play's point read to a tile): left alone its towers fell while the game's stood, and when its
        king fell -- or any tower in overtime -- it stopped and the bot with it (2026-12-02: a match lost at 10 elixir
        from second 47; two more left mid-battle). So a tower the game still has cannot fall here (SPARE hit points on
        top of the game's: sim.cr_live.see shows the bot the game's own), and one the game has lost falls here too:
        the crowns, the pocket tiles and the match's end are the game's."""
        if not real:  # a frame with no towers listed (the last one): nothing to follow
            return
        if self.towers_j is None:
            self.towers_j = [x for x in self.lb.battle().getWorld().present()
                             if str(x.getClass().getSimpleName()) == "TowerEntity"]
        for x in self.towers_j:
            hp = real.get((int(x.side()), int(x.x()), int(x.y())))
            h = x.getHitPoints()
            if not h.alive():
                continue
            if hp and hp[0] > 0:
                h.setMaximum(int(hp[1]) + SPARE)
                h.setHitPoints(int(hp[0]) + SPARE)
            else:
                h.setHitPoints(0)

    def _set_troops(self, units):
        """The twin's troops follow the game's too. Left alone they were the game's in 1 frame of 4 (out/_sync.py, 6
        recorded matches: 17% of the game's troops not in the twin and a third as many only in it, our Ice Wizard
        alive here in half the frames it was dead there), and a fork's forecast of the towers' damage 5 seconds on was
        worse than saying 'none' (off by 642 hit points against 441; followed: 192, the troops the game's in 3 frames
        of 4). One in both takes the game's hit points and point; one the game has had for two frames and the twin has
        not is placed; one the twin has had for two frames and the game has not, of a kind the game lists, dies.
        units: (uid, side, name, x, y, hp, max hp)."""
        if self.unsynced:
            return
        try:
            b = self.lb.battle()
            w = b.getWorld()
            left = {}
            for m in w.present():
                h = m.getHitPoints() if str(m.getClass().getSimpleName()) == "CharacterEntity" else None
                if h is not None and h.alive():
                    left.setdefault((int(m.side()), base(str(m.getData().name()))), []).append(m)
            new, lost = set(), set()
            for uid, side, name, x, y, hp, top in units:
                key = (side, base(name))
                self.listed.add(key)
                c = left.get(key)
                if c:
                    m = min(c, key=lambda m: abs(int(m.x()) - x) + abs(int(m.y()) - y))
                    c.remove(m)
                    h, v = m.getHitPoints(), m.getView()
                    if top > 0:
                        h.setMaximum(int(top))
                        h.setHitPoints(int(hp))
                    v.setX(int(x))
                    v.setY(int(y))
                    continue
                new.add(uid)
                if uid in self.odd[0] and name not in self.unplaceable:
                    for row in dict.fromkeys((name, base(name))):  # the Hero Ice Wizard is its card's to make (its
                        try:                                       # riders): the plain one stands in
                            b.deploy(int(self.lb.tick()), w.getRecords().unit(row), LEVEL, int(side), int(x), int(y),
                                     f"s{uid}_{self.n}")
                            break
                        except Exception:
                            pass
                    else:
                        self.unplaceable.add(name)
            for key, c in left.items():
                for m in c:
                    i = int(m.getId())
                    lost.add(i)
                    if i in self.odd[1] and key in self.listed:
                        m.getHitPoints().setHitPoints(0)
            self.odd = (new, lost)
        except Exception as err:  # the twin as it was before, rather than a bot that stops
            self.unsynced = True
            print(f"twin: its troops no longer follow the game's: {str(err).splitlines()[0][:200]}", flush=True)

    def fork_into(self, S, seat, targets, seeds):
        """Copies of the twin's battle as it stands, as `seat` knows it, into the battles `targets` of the vector S
        (VectorBattle.fork_from: the enemy's unseen hand dealt again, random numbers of their own, both by `seeds`),
        their towers at the game's hit points. The twin's own hold SPARE over the game's (_set_towers), which a copy
        that is to play on must not; and the twin written as a replay (sim.cr_look.replay_of) carried neither: its
        towers were the simulator's, fell before the game's, and the lookahead had a battle already over to start from
        (live 2026-12-03: two matches left in their last seconds)."""
        if self._fork is None:  # the twin's vector lends its one place to the live battle's environment
            def private(obj, name):
                f = obj.getClass().getDeclaredField(name)
                f.setAccessible(True)
                return f.get(obj)

            self._fork = private(self.v._env, "envs"), private(self.lb, "env")
        envs, env = self._fork
        envs[0] = env
        held = []
        # the game's elixir, both sides: the twin's own was over 1 off the enemy's in 35% of frames and ours in 7%
        # (out/_twin_drift.py, 3 recorded matches). Only in the copies: a play the twin is still to give pays from its own
        sides = [self.lb.battle().getMatch().side(i) for i in (0, 1)]
        if self._bar is None:
            self._bar = sides[0].getClass().getDeclaredField("elixir")
            self._bar.setAccessible(True)
        bars = [int(x.getElixir()) for x in sides]
        for x, e in zip(sides, self.elixir or bars):
            self._bar.setInt(x, int(e))
        for x in self.towers_j or ():
            h = x.getHitPoints()
            hp, top = int(h.getHitPoints()), int(h.getMaximum())
            if h.alive() and top > SPARE:
                held.append((h, hp, top))
                h.setHitPoints(max(hp - SPARE, 1))
                h.setMaximum(top - SPARE)
        try:
            try:
                S.fork_from(self.v, 0, seat, targets, shuffles=seeds, seeds=seeds)
            except Exception:  # an enemy play that ran since the twin's last decision still counts as waiting there
                # and a seat's fork cannot withdraw it (1 lookahead in 18 over two recorded matches): the battle as
                # it is, the enemy's hand the link's own
                S.fork_from(self.v, 0, -1, targets, seeds=seeds)
        finally:
            for x, e in zip(sides, bars):
                self._bar.setInt(x, e)
            for h, hp, top in held:
                h.setMaximum(top)
                h.setHitPoints(hp)

    def add(self, tick_ran, side, card, x, y):
        self.plays.append((max(0, tick_ran - DELAY), side, card, x, y))

    def observation(self, seat):
        return np.asarray(self.lb.observation(seat), dtype=np.int32), np.asarray(self.lb.mask(seat), dtype=bool)

    def towers(self):
        """[side][king, left, right] HP, from seat 0's last observation (side 0's own frame is the world's)."""
        o, Hd = self.lb.observation(0), self.s.header
        return [[int(o[Hd[f"{w}_{t}_hp"][0]]) for t in ("king", "left", "right")] for w in ("own", "enemy")]


def landed(frame, side, card, seen):
    """Where `side`'s play of `card` landed, from what is new in `frame`: (x, y), or None."""
    objs = [(u["name"] or "", u["x"], u["y"], u["kind"] in (0, 1)) for u in frame["units"]
            if u["team"] == side and u["uid"] not in seen and u["kind"] in (0, 1)]
    objs += [(s["name"] or "", s["x"], s["y"], False) for s in frame["spells"]
             if s["team"] == side and (s["name"], s["x"], s["y"]) not in seen]
    objs = [o for o in objs if not any(c in o[0] for c in CHILDREN)] or objs
    mine = [o for o in objs if base(o[0]) == card] or objs
    if not mine:
        return None
    x, y = np.mean([o[1] for o in mine]), np.mean([o[2] for o in mine])
    if mine[0][3]:  # a unit: the play's tile centre
        x, y = (x // TILE) * TILE + TILE // 2, (y // TILE) * TILE + TILE // 2
    return int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1)), [form(o[0]) for o in mine if base(o[0]) == card]


def see(twin, obs, frame, seat, before, gap):
    """`seat`'s observation with the board as the game has it: the twin's towers and troops are replaced by the
    frame's own units (name, point, hit points, state; the move since the last look scaled to a decision's 5 ticks),
    a unit's other fields taken from the twin's row of the same name and side when it has one. The twin's spells and
    projectiles stay. `before`: {uid: (x, y)} of the last look, updated here; `gap`: ticks since it. -> the observation."""
    s, e = twin.s, twin.s.entity
    H, E = s.header_ints, s.entity_ints
    obs = obs.copy()
    n = int(obs[s.header["entity_count"][0]])
    rows = obs[H: H + n * E].reshape(n, E)
    body = (rows[:, e["kind"]] == s.kinds["character"]) | (rows[:, e["kind"]] == s.kinds["tower"])
    pool, rest, used, out = rows[body], rows[~body], set(), []
    bit = {name: 1 << i for i, name in enumerate(s.flag_names)}
    now = {}
    for u in sorted(frame["units"], key=lambda u: u["kind"] not in (2, 3)):  # towers first, as the twin lists them
        rid = twin.ids.get(u["name"] or "")
        if rid is None or u["hp"] <= 0:
            continue
        side = 0 if u["team"] == seat else 1
        x, y = to_world(seat, u["x"], u["y"])
        same = [i for i in range(len(pool)) if i not in used and pool[i, e["side"]] == side
                and (pool[i, e["row"]] == rid or base(twin.names[pool[i, e["row"]]]) == base(u["name"]))]
        if same:
            i = min(same, key=lambda i: abs(int(pool[i, e["x"]]) - x) + abs(int(pool[i, e["y"]]) - y))
            used.add(i)
            r = pool[i].copy()
            hidden = r[e["hp"]] < 0 and u["hp"] >= u["max_hp"]  # a health bar the screen does not draw
        else:
            r, hidden = np.zeros(E, dtype=obs.dtype), False
            tower = u["kind"] in (2, 3)
            r[e["kind"]] = s.kinds["tower"] if tower else s.kinds["character"]
            r[e["flags"]] = (bit["alive"] | bit["air"] * bool(u["flying"]) | bit["building"] * (u["kind"] != 0)
                             | bit["king"] * (u["kind"] == 2) | bit["awake"] * (u["kind"] == 3))
            r[e["level"]], r[e["target"]] = LEVEL, -1
        r[e["row"]], r[e["side"]], r[e["x"]], r[e["y"]] = rid, side, x, y
        r[e["hp"]], r[e["max_hp"]], r[e["state"]] = (-1 if hidden else u["hp"]), u["max_hp"], u["state"]
        was = before.get(u["uid"])
        r[e["dx"]], r[e["dy"]] = (0, 0) if was is None or gap <= 0 else ((x - was[0]) * 5 // gap, (y - was[1]) * 5 // gap)
        now[u["uid"]] = (x, y)
        out.append(r)
    before.clear()
    before.update(now)
    rows = np.array(out + list(rest), dtype=obs.dtype).reshape(-1, E)[: s.max_entities]
    obs[H:] = 0
    obs[H: H + rows.size] = rows.ravel()
    obs[s.header["entity_count"][0]] = len(rows)
    for who, team in (("own", seat), ("enemy", 1 - seat)):
        for which in ("king", "left", "right"):
            obs[s.header[f"{who}_{which}_hp"][0]] = 0
        for u in frame["units"]:
            if u["team"] == team and u["kind"] in (2, 3):
                which = "king" if u["kind"] == 2 else "left" if to_world(seat, u["x"], u["y"])[0] < W // 2 else "right"
                obs[s.header[f"{who}_{which}_hp"][0]] = max(u["hp"], 0)
                obs[s.header[f"{who}_{which}_max_hp"][0]] = u["max_hp"]
    obs[s.header["elixir"][0]] = frame["players"][seat]["elixir_milli"] * 10
    obs[s.header["crowns"][0]] = frame["players"][seat]["crowns"]
    obs[s.header["crowns_enemy"][0]] = frame["players"][1 - seat]["crowns"]
    return obs


def lead(s, obs, decisions):
    """The observation with every unit moved on as it moved last (its dx, dy a decision) for `decisions` decisions:
    the board about when a play decided now is given (live 10 ticks late, out/_delay.py). ponytail: a straight line,
    no turning at a bridge or stopping at a target; the twin played on, if this is too rough."""
    e, E = s.entity, s.entity_ints
    obs = obs.copy()
    rows = obs[s.header_ints:].reshape(-1, E)
    rows[:, e["x"]] = np.clip(rows[:, e["x"]] + decisions * rows[:, e["dx"]], 0, W - 1)
    rows[:, e["y"]] = np.clip(rows[:, e["y"]] + decisions * rows[:, e["dy"]], 0, H - 1)
    return obs


REACH = 3500  # the circle of a Poison or a Graveyard, about; world units


def aim(s, names, obs, mask):
    """Closes, in `mask`, the tiles where a spell in the hand reaches no enemy. Live 2026-12-02 (the dumps of 39
    matches) the imitation bots spent a Graveyard in 8 on no tower, a Poison in 6 on nothing, and half their Barbarian
    Barrels rolled at nobody: a spell is right to a tile or two, and the networks' tile is not (exact tile 19%).
    Poison: an enemy within REACH; Graveyard: an enemy tower or building within REACH; the Barrel: an enemy on the
    ground in its lane ahead. `obs`: a seat's observation (enemies are side 1, ahead is +y)."""
    e, H, E = s.entity, s.header_ints, s.entity_ints
    n = int(obs[s.header["entity_count"][0]])
    rows = obs[H: H + n * E].reshape(n, E).astype(np.int64)
    tower = rows[:, e["kind"]] == s.kinds["tower"]
    foe = rows[(rows[:, e["side"]] == 1) & (tower | (rows[:, e["kind"]] == s.kinds["character"]))]
    bit = {name: 1 << i for i, name in enumerate(s.flag_names)}
    built = (foe[:, e["kind"]] == s.kinds["tower"]) | (foe[:, e["flags"]] & bit["building"] != 0)
    ground = foe[:, e["flags"]] & bit["air"] == 0
    tiles = s.cols * s.rows
    dx = foe[:, e["x"], None] - ((np.arange(tiles) % s.cols) * TILE + TILE // 2)  # (enemies, tiles)
    dy = foe[:, e["y"], None] - ((np.arange(tiles) // s.cols) * TILE + TILE // 2)
    near = dx * dx + dy * dy <= REACH * REACH
    for k, card in enumerate(obs[list(s.header["hand_card"])]):
        name = names[card] if 0 <= card < len(names) else ""
        if name == "Poison":
            ok = near
        elif name == "Graveyard":
            ok = near & built[:, None]
        elif name == "BarbLog":
            ok = (abs(dx) <= 1500) & (dy >= -500) & (dy <= 5000) & ground[:, None]
        else:
            continue
        mask[1 + k * tiles: 1 + (k + 1) * tiles] &= ok.any(0)
    return mask


def seen_of(frame):
    return {u["uid"] for u in frame["units"]} | {(s["name"], s["x"], s["y"]) for s in frame["spells"]}


class Follower:
    """Feeds live frames to a Twin: the first frame deals, each card that leaves a hand is a play (where it landed
    read from the same frame), a newly seen Evo / Hero form sets that card's slot. -> the twin at the frame's tick."""

    def __init__(self, twin, our_side, our_forms):
        self.t, self.side, self.forms = twin, our_side, our_forms
        self.prev = None
        self.seen = set()

    def feed(self, f):
        t = self.t
        if self.prev is None:
            order = [p["hand"] + [p["next_card"]] + p["cycle"] for p in f["players"]]
            flags = {0: {}, 1: {}}
            flags[self.side] = dict(self.forms)
            t.start(order, flags)
        rebuild = False
        if self.prev is not None:
            for side in (0, 1):
                was, now = self.prev["players"][side]["hand"], f["players"][side]["hand"]
                for k, (a, b) in enumerate(zip(was, now)):
                    if a != b and a:
                        where = landed(f, side, a, self.seen)
                        x, y, forms = where if where else ((W // 2, H // 4) if side == 0 else (W // 2, 3 * H // 4)) + ([],)
                        t.add(f["tick"], side, a, x, y)
                        rebuild = True
                        if forms and max(forms):
                            t.set_flag(side, a, max(forms))
        self.seen |= seen_of(f)
        self.prev = f
        t.elixir = [p["elixir_milli"] * 10 for p in f["players"]]
        t.log.append((f["tick"], {(u["team"], u["x"], u["y"]): (u["hp"], u["max_hp"])
                                  for u in f["units"] if u["kind"] in (2, 3)},
                      [(u["uid"], u["team"], u["name"], u["x"], u["y"], u["hp"], u["max_hp"]) for u in f["units"]
                       if u["kind"] not in (2, 3) and u["hp"] > 0 and (u["name"] or "") in t.ids]))
        if rebuild:
            t.rebuild(f["tick"] + 1)
        else:
            t.advance(f["tick"] + 1)  # a play runs on its tick: its hand change shows after that tick
        if t.lb.done() and not f.get("game_over"):
            # the twin's match is over and the game's is not (a tower fell in the twin between two frames, in
            # overtime): a new twin dealt as the hands stand now and run to this tick with the game's towers. Its
            # elixir is not the game's (full): the bridge reads elixir from the frame.
            log, flags, plays = t.log, t.flag, t.plays
            try:
                t.start([p["hand"] + [p["next_card"]] + p["cycle"] for p in f["players"]], flags)
            except AssertionError:  # hands the game never deals at a start (a Mirror among them, live 2026-12-02)
                t.plays, t.log = plays, log
                return
            t.log = log
            t.advance(f["tick"] + 1)
            self.restarts = getattr(self, "restarts", 0) + 1
            print(f"twin restarted at tick {f['tick']} (its match had ended)", flush=True)


def check(path):
    """Rebuild a recorded live battle and compare it with what happened: towers, and the hands the twin holds."""
    import time

    frames = [json.loads(line) for line in open(path)]
    side = frames[-1]["meta"]["local_team"]
    t = Twin()
    fol = Follower(t, side, {"Knight": 1, "FirespiritHut": 1, "IceWizard": 2})
    spent, worst = [], 0
    hand_ok = hand_n = 0
    for f in frames:
        a = time.perf_counter()
        fol.feed(f)
        spent.append(time.perf_counter() - a)
        for s in (0, 1):
            hand_n += 1
            hand_ok += t.hand(s) == f["players"][s]["hand"]
        if f["tick"] % 500 < 10 or f is frames[-1]:
            real = [p["tower_hp"] for p in f["players"]]
            twin = t.towers()
            print(f"tick {f['tick']:5d}  real towers {real}  twin {twin}", flush=True)
    print(f"plays {len(t.plays)}, hands matching {hand_ok}/{hand_n}, plays not in the twin's hand {t.desync}, "
          f"{1000 * np.mean(spent):.0f} ms a frame mean, {1000 * max(spent):.0f} ms max; decks {t.decks}, "
          f"flags {t.flag}")


def frames_check():
    """A seat's action tile, sent the way sim.cr_play sends it (to_world, then the game's point), puts the unit on
    that tile of the seat's own observation: its own left lane stays its own left lane, for both seats."""
    t = Twin()
    s, e = t.s, t.s.entity
    t.start([["Knight", "Archer", "Goblins", "Giant", "Pekka", "Minions", "Balloon", "Witch"]] * 2, {0: {}, 1: {}})
    for _ in range(200):  # past the start's cooldown
        t.lb.step()
    col, row = 3, 10  # the seat's left lane, before its own princess tower
    for seat in (0, 1):
        x, y = to_world(seat, col * TILE + TILE // 2, row * TILE + TILE // 2)
        assert str(t.lb.play(seat, 0, x, y, f"k{seat}").refusal()) == "NONE"
    for _ in range(DELAY + 5):
        t.lb.step()
    for seat in (0, 1):
        o = np.asarray(t.lb.observation(seat))
        n = int(o[s.header["entity_count"][0]])
        rows = o[s.header_ints: s.header_ints + n * s.entity_ints].reshape(n, -1)
        own = [(int(r[e["x"]]) // TILE, int(r[e["y"]]) // TILE) for r in rows
               if r[e["kind"]] == s.kinds["character"] and r[e["side"]] == 0]  # side 0: the seat's own
        assert own and abs(own[0][0] - col) <= 1 and abs(own[0][1] - row) <= 2, (seat, own, (col, row))
    print("frames ok: a seat's tile lands on that tile, both seats")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", help="a recorded battle (rb_play --dump); without it, the seats' frames are checked")
    a = ap.parse_args()
    check(a.check) if a.check else frames_check()
