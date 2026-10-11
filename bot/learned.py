"""The learned brain (M2 part 2): what a pro would play in this spot, learned from the lessons. Everything the live
bot and the training share lives here, so the two can't see different inputs: the Encoder (a lesson or a live state
-> unit planes on the 18x32 grid, a numbers vector, hand tokens), the net, and LearnedBrain.decide(state, t)."""
import math
from dataclasses import replace

import numpy as np
import torch
from torch import nn

from bot.brain import (COLS, LONE_OK, OWN_FIRST_ROW, ROWS, SPELL_KILLS, Play, Threat, base, load_cards, spell_catch,
                       spell_units, spell_worth)
from bot.units import AIR, TANKS, card_name
from recording.lessons import ANYWHERE, legal_tiles

PLANES = 7  # 0/1 our/their troops, 2/3 our/their air, 4/5 our/their buildings, 6 their tanks
MAX_COUNT = 3.0  # units per cell and plane: more counts as this many
TOWERS = ("enemy_left", "enemy_king", "enemy_right", "friendly_left", "friendly_king", "friendly_right")
TOWER_VALUE = {"up": 1.0, "destroyed": 0.0}  # anything else (unknown, not read): 0.5
MATCH_SECONDS = 300.0  # 3 min + overtime
SCALARS = 3 + len(TOWERS)  # elixir / 10, elixir read, seconds / 300, the towers
INPUTS = ("planes", "scalars", "theirs", "slots", "costs", "playable")
UNK = 0  # vocab[0] is "<unk>"


class Encoder:
    def __init__(self, vocab, cards):
        self.vocab, self.cards = list(vocab), cards
        self.index = {name: i for i, name in enumerate(self.vocab)}
        self.air = {card_name(c, cards) for c in AIR}
        self.tank = {card_name(c, cards) for c in TANKS}

    def token(self, name):
        return self.index.get(name, UNK) if name else UNK

    def cost(self, name):
        return self.cards.get(base(name), (None,))[0] if name else None

    def encode(self, hand, next_card, elixir, t_battle, towers, units, slack=0.0):
        """slack: elixir a card may still be short and count as playable (training: the elixir is read as a pro
        starts dragging; live: 0)."""
        planes = np.zeros((PLANES, ROWS, COLS), np.float32)
        theirs = np.zeros(len(self.vocab), np.float32)
        for name, x, y, ours in units:
            x, y, side = min(COLS - 1, max(0, int(x))), min(ROWS - 1, max(0, int(y))), 0 if ours else 1
            planes[side, y, x] += 1
            if name in self.air:
                planes[2 + side, y, x] += 1
            if self.cards.get(base(name), (None, None))[1] == "Building":
                planes[4 + side, y, x] += 1
            if not ours:
                planes[6, y, x] += name in self.tank
                theirs[self.token(name)] = 1.0
        hand = (list(hand) + [None] * 4)[:4]
        costs = [self.cost(c) for c in hand]
        scalars = [0.0 if elixir is None else elixir / 10, float(elixir is not None),
                   min(t_battle, MATCH_SECONDS) / MATCH_SECONDS] + [TOWER_VALUE.get(towers.get(t), 0.5) for t in TOWERS]
        return {"planes": np.minimum(planes, MAX_COUNT) / MAX_COUNT,
                "scalars": np.array(scalars, np.float32),
                "theirs": theirs,
                "slots": np.array([self.token(c) for c in hand] + [self.token(next_card)], np.int64),
                "costs": np.array([(c or 0) / 10 for c in costs], np.float32),
                "playable": np.array([c is not None and (elixir is None or k is None or k <= elixir + slack)
                                      for c, k in zip(hand, costs)], bool)}


NEG = -1e9  # a masked logit
RIVER = slice(15, 17)


class BrainNet(nn.Module):
    """Unit planes + each cell's position -> conv trunk; with the numbers, the opponent's cards and the next card -> a
    context. Choice head: wait vs each hand card (its token + cost). Tile head: the trunk's map + the context and the
    chosen card -> a score per tile, plus where that card usually goes (a learned map per card). Without the position
    channels and that map the tile head can't tell one cell from another on an empty board."""

    def __init__(self, vocab_size, dim=64):
        super().__init__()
        self.dim = dim
        self.card = nn.Embedding(vocab_size, dim)
        ys, xs = torch.meshgrid(torch.linspace(0, 1, ROWS), torch.linspace(0, 1, COLS), indexing="ij")
        self.register_buffer("coords", torch.stack([xs, ys])[None], persistent=False)
        self.trunk = nn.Sequential(nn.Conv2d(PLANES + 2, 32, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(32, dim, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(dim, dim, 3, padding=2, dilation=2), nn.ReLU())  # sees ~4 tiles around
        self.theirs = nn.Linear(vocab_size, dim)
        self.context = nn.Sequential(nn.Linear(3 * dim + SCALARS, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU())
        self.wait = nn.Linear(dim, 1)
        self.slot = nn.Sequential(nn.Linear(2 * dim + 1, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.cond = nn.Linear(2 * dim, dim)
        self.tile = nn.Conv2d(dim, 1, 1)
        self.where = nn.Embedding(vocab_size, ROWS * COLS)
        nn.init.zeros_(self.where.weight)

    def forward(self, planes, scalars, theirs, slots, costs, playable, card=None, tile_mask=None):
        f = self.trunk(torch.cat([planes, self.coords.expand(len(planes), -1, -1, -1)], 1))
        ctx = self.context(torch.cat([f.mean((2, 3)), scalars, self.theirs(theirs), self.card(slots[:, 4])], 1))
        hand = self.card(slots[:, :4])
        s = self.slot(torch.cat([ctx[:, None].expand(-1, 4, -1), hand, costs[..., None]], 2)).squeeze(2)
        choice = torch.cat([self.wait(ctx), s], 1)
        choice = choice.masked_fill(~torch.cat([torch.ones_like(playable[:, :1]), playable], 1), NEG)
        if card is None:
            return choice, None
        g = torch.relu(f + self.cond(torch.cat([ctx, self.card(card)], 1))[:, :, None, None])
        tile = self.tile(g).flatten(1) + self.where(card)
        if tile_mask is not None:
            tile = tile.masked_fill(~tile_mask.flatten(1), NEG)
        return choice, tile


def strict_tiles(card, towers, cards):
    """legal_tiles without the river rows for troops and buildings: the lessons allow row 16 (tags sit a little
    high), the game refuses a tap there."""
    ok = legal_tiles(card, towers, cards).copy()
    if cards.get(base(card), (None, None))[1] not in (None, "Spell") and base(card) not in ANYWHERE:
        ok[RIVER] = False
    return ok


def save(net, vocab, path, **extra):
    torch.save({"model": net.state_dict(), "vocab": list(vocab), "dim": net.dim, **extra}, path)


class LearnedBrain:
    """The trained net as a brain for bot.loop: decide(state, t) -> Play(slot 0-3, tile) or None (wait)."""
    NEW_BATTLE = 20.0  # s without a decision: a new battle, its clock restarts (the loop passes wall-clock t)
    PLAY_FROM = 0.40  # P(play at all) from which it plays. Full-run net on the val split: it then plays on 62% of the
    # moments the pros played and waits on 68% of their waits (plays on 45% of moments, pros 42%); the argmax alone,
    # where one card must beat waiting, played on 8% and waited on 97%
    REFUSED_AFTER, REFUSED_WITHIN = 1.0, 5.0  # s after a play: a card still in its slot means the game refused the
    # tile (a landed card leaves its slot); the tile is masked for the rest of the battle. Live 2026-09-29: the net
    # tapped the wall behind our king tower every second for whole matches, the elixir stuck at 10

    def __init__(self, path="models/brain/best.pt", cards=None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.cards = cards or load_cards()
        self.enc = Encoder(ck["vocab"], self.cards)
        self.net = BrainNet(len(ck["vocab"]), ck["dim"])
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.start = self.last = None
        self.refused, self.last_play = set(), None  # tiles the game refused this battle; (slot, card, tile, t)

    def new_battle(self, t):
        """The loop says when a battle starts (a Play Again rematch can come sooner than NEW_BATTLE)."""
        self.start = self.last = t
        self.refused, self.last_play = set(), None

    def decide(self, state, t, force=False):
        if self.last is None or t - self.last > self.NEW_BATTLE:
            self.start = t
            self.refused, self.last_play = set(), None
        self.last = t
        if self.last_play and self.REFUSED_AFTER <= t - self.last_play[3] <= self.REFUSED_WITHIN:
            slot, card, tile, _ = self.last_play
            if state.hand[slot] == card:
                self.refused.add(tile)
            self.last_play = None
        play = self.choose(state.hand, state.next_card, state.elixir, t - self.start,
                           getattr(state, "towers", None) or {}, [(u.name, u.x, u.y, u.ours) for u in state.units],
                           force, self.refused)
        if play:
            self.last_play = (play.slot, state.hand[play.slot], play.tile, t)
        return play

    def overruled(self):
        """Its last play was not made (a brain above played another): the card staying in its slot says nothing of
        whether the game refused the tile."""
        self.last_play = None


    def choose(self, hand, next_card, elixir, t_battle, towers, units, force=False, refused=()):
        """-> Play, or None to wait: it plays its best card when playing at all is at least PLAY_FROM likely. force:
        the best card to play, never a wait (None only when no card can be played): the offline test scores the card
        choice apart from the timing. refused: tiles never to choose (the game refused them this battle)."""
        x = {k: torch.as_tensor(v)[None] for k, v in self.enc.encode(hand, next_card, elixir, t_battle, towers,
                                                                       units).items()}
        with torch.no_grad():
            choice = self.net(**x)[0][0]
            if not force and 1 - float(torch.softmax(choice, 0)[0]) < self.PLAY_FROM:
                return None
            choice[0] = NEG
            c = int(choice.argmax())
            if choice[c] <= NEG / 2:
                return None
            card = hand[c - 1]
            ok = strict_tiles(card, towers, self.cards)
            for rx, ry in refused:
                ok[ry, rx] = False
            if not ok.any():
                return None
            _, tile = self.net(**x, card=torch.tensor([self.enc.token(card)]), tile_mask=torch.as_tensor(ok)[None])
        y, tx = divmod(int(tile[0].argmax()), COLS)
        return Play(c - 1, (tx, y))


class Guarded:
    """The learned brain plays, except where the deck's rule brain must answer: a tank gets the tank killer (the
    user's rule; with it in hand but not yet affordable, it waits for the elixir), a swarm the spell it is big
    enough for; the rule brain's `answer` says which (its last-resort Mini P.E.K.K.A on a lone troop is the net's
    call). The net never learned either: when the card is in hand it plays the Mini P.E.K.K.A 2% of the time a pro
    does 19%, Fireball 0-3% against 10%, Arrows 5-8% against 19-21% (the test split, 2026-09-30). And a push gets a
    troop in its lane: without one of ours sent there in the last LANE_HOLD s, the net's play stands only if it is
    one, else the rule brain's defender goes in front of the push. Of the 25 losses of 2026-09-30 whose first tower
    fell in the first 75 s, 12 had no troop of ours in that lane while the push took it (13 s on average), 13 met it
    with a spell first, 6 sent troops to the other lane meanwhile (runs/review/opening_report_0930.log)."""
    LANE_HOLD = 6.0  # s a troop of ours sent to a lane holds it (no Giant: it walks past the push to their tower)
    KNOWN = 4  # of their cards named: half their deck, enough to say it has none the tank killer is kept for
    # The counter-push: a push of theirs met by a troop of ours (sent into it, or there LANE_HOLD s before it came),
    # gone from our half COUNTER_QUIET s by what this brain saw (the loop asks nothing for 1 s after a play: one missed
    # frame then is no beaten push) and at most COUNTER_AFTER s, with a troop of ours still on our half in that lane,
    # gets the Giant at the lane's bridge, with COUNTER_FROM elixir held and them counted at COUNTER_THEIRS or less
    # (bot.elixir; not counted: no limit). Once a push; a push is its lane's enemy troops with no gap of PUSH_GAP s.
    # COUNTER_FROM was 7 (the Giant and 2 for support) to 2026-10-01: it fired 5 times in 20 matches, our elixir under 7
    # after 126 of 150 beaten pushes (runs/review/counter_why_0930.log); the defenders left standing are its support.
    # v35 (recording.value_model, 159 matches): the counter-push +130 HP a play over what the state foretold, the best
    # rule but rare (79 plays); after 4,353 pushes gone the chance came within 5 s after 469, within 10 s after 587 (our
    # elixir back for the Giant): COUNTER_AFTER 5 -> 10, COUNTER_THEIRS 6 -> 8.
    # v36 put them back: over 219 matches v35's 46 counters gained +2 +- 72 (v31-v34's +11; the +189 was the older
    # versions'), and its defenders after them -81 +- 26 (v31-v34 -19): 14-26.
    COUNTER_QUIET, COUNTER_AFTER, COUNTER_FROM, COUNTER_THEIRS, PUSH_GAP = 1.0, 5.0, 5.0, 6.0, 3.0
    # Right behind our king tower, a left and a right lane's (row 30: the last row refused every tap, 2026-09-30).
    BEHIND_KING = ((8, 30), (9, 30))
    # The user's snipe (2026-10-05): ranged troops that lock on our Giant, the Musketeer to snipe them; tiles from the
    # Giant one is on it (a Wizard's range 5.5) or coming to it; rows behind the Giant the Musketeer goes.
    SNIPER, SNIPED = "Musketeer", frozenset({"Wizard", "Witch", "Executioner", "Electro Wizard", "Ice Wizard",
                                             "Musketeer"})
    LOCKED, SEEN, SNIPE_BEHIND = 6.0, 12.0, 3
    # Their siege buildings, and what goes for one (the first in hand): air it can't hit, then melee under it, then a
    # Fireball on it; s before another answer.
    SIEGE, SIEGE_ANSWERS, SIEGE_AGAIN = frozenset({"Mortar", "X-Bow"}), ("Minions", "Mini P.E.K.K.A", "Knight",
                                                                       "Fireball"), 12.0

    def __init__(self, rules, learned):
        self.rules, self.learned = rules, learned
        self.held = {}  # lane (0 left, 1 right) -> when a troop of ours last went there, on our half
        self.pushes = {}  # lane -> [first, last seen, counter-pushed, met] of their last push there
        self.calm = None  # when this brain first saw our half clear of them, since they were last on it
        self.sieged = float("-inf")  # when a troop last went for their Mortar or X-Bow

    def new_battle(self, t):
        self.learned.new_battle(t)
        self.held, self.pushes, self.calm = {}, {}, None
        self.sieged = float("-inf")

    def decide(self, state, t):
        for lane in {int(th[0] >= COLS / 2) for th in state.threats}:
            p = self.pushes.get(lane)
            if p and t - p[1] <= self.PUSH_GAP:
                p[1] = t
            else:
                self.pushes[lane] = [t, t, False, t - self.held.get(lane, float("-inf")) < self.LANE_HOLD]
        self.calm = None if state.threats else (t if self.calm is None else self.calm)
        play = self._decide(state, t)
        if play and self._holds(state, play):
            lane = int(play.tile[0] >= COLS / 2)
            self.held[lane] = t
            if (p := self.pushes.get(lane)) and t - p[1] <= self.PUSH_GAP:
                p[3] = True  # met
        return play

    def _decide(self, state, t):
        if state.threats:  # under attack the rule brain's decide is its defence: nothing else moves
            gap = self.rules.defended_at
            self.rules.answer = self.rules.saving = None
            play = self.rules.decide(state, t)
            if play and self.rules.answer in ("tank", "spell", "barbarians", "knight", "rush", "pekka"):  # rush: a Hog Rider's,
                # never left to a lane held by a defender sent before it came
                self.why = self.rules.answer  # the play log says why each play went
                return play
            if self.rules.saving is not None:  # waiting for the tank killer's elixir
                return None
            self.rules.defended_at = gap  # its other defences are the net's to choose: the gap stays unspent
            self.why = "net"  # _hold: "defender" when the rule brain's goes instead
            return self._hold(state, t, self._net(state, t))
        if (siege := self._siege(state, t)) is not None:
            self.why = "mortar"
            return siege
        snipe = self._snipe(state)
        if snipe == "wait":  # their Wizard on its way to our Giant: the Musketeer kept for it, unless at full
            if (state.elixir or 0) < self.rules.OVERFLOW:
                return None
        elif snipe:
            self.why = "snipe"
            return snipe
        play = self._counter(state, t)
        self.why = "counter" if play else "net"
        play = play or self._net(state, t)
        if play is None and (state.elixir or 0) >= self.rules.OVERFLOW:  # waiting only wastes it now
            if (play := self._knight_at_bridge(state)) is not None:
                self.why = "knight at the bridge"
            elif (play := self._giant_behind_king(state)) is not None:
                self.why = "giant behind the king"
            else:  # the net's best card (bot.bughunt: 4-11 s at full in 5 of 114 matches' starts)
                play = self._net(state, t, force=True)
                self.why = "net, at full elixir"
        return play

    def _siege(self, state, t):
        """Their Mortar or X-Bow seen, no push on our half: a troop it can't hit at our bridge in its lane (SIEGE_ANSWERS:
        Minions fly, the Mini P.E.K.K.A and the Knight stand under it), else a Fireball on it -> Play, or None; once per
        SIEGE_AGAIN s (the user, 2026-10-06: their Mortar shelled our tower, nothing went for it)."""
        units = getattr(state, "units", None) or ()
        siege = [u for u in units if not u.ours and base(u.name) in self.SIEGE]
        if not siege or t - self.sieged < self.SIEGE_AGAIN:
            return None
        m = max(siege, key=lambda u: u.y)
        ready = {base(c): i for i, c in enumerate(state.hand)
                 if c and base(c) in self.rules.cards and self.rules.cards[base(c)][0] <= (state.elixir or 0)}
        card = next((c for c in self.SIEGE_ANSWERS if c in ready), None)
        if card is None:
            return None
        self.sieged = t
        x = min(max(m.x, 0), COLS - 1)
        tile = (x, m.y) if self.rules.cards[card][1] == "Spell" else (x, OWN_FIRST_ROW)
        return Play(ready[card], tile)

    def _snipe(self, state):
        """The user's rule (2026-10-05): their Wizard (or another ranged troop of SNIPED) put on our Giant: once it is
        on it (LOCKED tiles), the Musketeer SNIPE_BEHIND rows behind the Giant, on our half, snipes it -> Play; "wait"
        while one is seen nearer than SEEN tiles but not on it yet, the Musketeer in hand; else None."""
        units = getattr(state, "units", None) or ()
        giants = [u for u in units if u.ours and base(u.name) in self.rules.TANKS]
        slot = next((i for i, c in enumerate(state.hand) if c and base(c) == self.SNIPER), None)
        if not giants or slot is None:
            return None
        near = [(math.hypot(u.x - g.x, u.y - g.y), g) for u in units if not u.ours and base(u.name) in self.SNIPED
                for g in giants]
        if not near:
            return None
        d, g = min(near, key=lambda dg: dg[0])
        if d > self.LOCKED:
            return "wait" if d <= self.SEEN else None
        if self.rules.cards[self.SNIPER][0] > (state.elixir or 0):
            return "wait"
        return Play(slot, (min(max(g.x, 0), COLS - 1), max(OWN_FIRST_ROW, g.y + self.SNIPE_BEHIND)))

    def _knight_at_bridge(self, state):
        """At full elixir, no push on our half: the Knight at the bridge in the rule brain's lane -> Play, or None (the
        user, 2026-10-11: recording.rule_scan, the net's Knight at the bridge +93 recent / +130 older HP a play over the
        state's prediction, +125 at full elixir; the Giant behind the king +2 / -70)."""
        knight = next((i for i, c in enumerate(state.hand) if c and base(c) == "Knight"), None)
        if knight is None or any(u.ours and u.y >= OWN_FIRST_ROW for u in getattr(state, "units", None) or ()):
            return None  # our defence still standing: the counter-push's, as for the Giant behind the king
        return Play(knight, (self.rules.LANES[self.rules.lane], self.rules.BRIDGE))

    def _giant_behind_king(self, state):
        """At full elixir, no push on our half: the Giant right behind our king tower in the rule brain's lane (the pros'
        Giant at the back, in their footage; it walks longest, the elixir back for its support) -> Play, or None. The
        net's full-elixir play was a lone Knight at the bridge most often (44% of 150 matches since 10-03). Not while
        a troop of ours stands on our half: the counter-push has it."""
        giant = next((i for i, c in enumerate(state.hand) if c and base(c) in self.rules.TANKS), None)
        if giant is None or self.rules.cards[base(state.hand[giant])][0] > (state.elixir or 0):
            return None
        if any(u.ours and u.y >= OWN_FIRST_ROW for u in getattr(state, "units", None) or ()):
            return None  # our defence still standing: the counter-push's Giant goes in front of it instead
        return Play(giant, self.BEHIND_KING[self.rules.lane])

    def _counter(self, state, t):
        """The Giant at the bridge of the lane whose push, met by a troop of ours, was just beaten -> Play, or None."""
        giant = next((i for i, c in enumerate(state.hand) if c and base(c) in self.rules.TANKS), None)
        theirs = getattr(state, "their_elixir", None)
        if (giant is None or (state.elixir or 0) < max(self.COUNTER_FROM, self.rules.cards[base(state.hand[giant])][0])
                or theirs is not None and theirs > self.COUNTER_THEIRS
                or self.calm is None or t - self.calm < self.COUNTER_QUIET):
            return None
        standing = {int(u.x >= COLS / 2) for u in getattr(state, "units", None) or ()
                    if u.ours and not u.tank and u.y >= OWN_FIRST_ROW}  # what is left of our defence
        for lane, p in self.pushes.items():
            _, last, done, met = p
            if not done and met and lane in standing and t - last <= self.COUNTER_AFTER:
                p[2] = True
                return Play(giant, (self.rules.LANES[lane], self.rules.BRIDGE))
        return None

    def _holds(self, state, play):
        """A play that holds its lane: a troop or building of ours on our half, not a tank."""
        card = base(state.hand[play.slot])
        return (self.rules.cards.get(card, (0, "Spell"))[1] != "Spell" and card not in self.rules.TANKS
                and play.tile[1] >= OWN_FIRST_ROW)

    def _hold(self, state, t, net):
        """The net's play, or the rule brain's defender for the push nearest our king when that push's lane has
        had no troop of ours for LANE_HOLD s and the net's play isn't one there. The tank killer only once KNOWN of
        their cards are named and none is one it is kept for (the rule brain's last resort on a lone troop was left to
        the net before this too)."""
        units = spell_units(getattr(state, "units", None) or [], getattr(state, "our_cards", None), t)

        def lone(th):  # a leftover Skeleton or a spirit, alone: the tower's, cheaper than any troop of ours
            near = [u.name for u in units if not u.ours and abs(u.x - th.x) <= 2 and abs(u.y - th.y) <= 2]
            return th.n == 1 and not th.tank and len(near) == 1 and near[0] in LONE_OK

        pushes = [th for th in (Threat(*th) for th in state.threats) if not lone(th)]
        if not pushes:
            return net
        push = max(pushes, key=lambda th: th.y)
        lane = int(push.x >= COLS / 2)
        if (t - self.held.get(lane, float("-inf")) < self.LANE_HOLD
                or net and self._holds(state, net) and int(net.tile[0] >= COLS / 2) == lane):
            return net
        theirs = set(getattr(state, "their_cards", None) or ())
        spare = len(theirs) >= self.KNOWN and not theirs & self.rules.KEPT_FOR
        slot, kept = {}, {}
        for i, c in enumerate(state.hand):
            if c and base(c) in self.rules.cards and self.rules.cards[base(c)][0] <= (state.elixir or 0):
                (slot if spare or base(c) != self.rules.TANK_KILLER else kept).setdefault(base(c), i)
        towers = getattr(state, "towers", None) or {}
        # The tank killer kept back unless no other defender is in hand and the net would wait: kept then (spells and
        # the Giant beside it) the bot played nothing for 16 s, 6 to 9 elixir, while a push took a tower to 38
        # (bot.bughunt, 2026-10-02 22:32).
        looked = getattr(state, "named", False) or bool(getattr(state, "units", None))  # the detector looked
        if (play := self.rules.defender(push, slot, units, towers, looked) or
                (None if net else self.rules.defender(push, {**slot, **kept}, units, towers, looked))) is None:
            return net
        if net:
            self.learned.overruled()
        self.why = "defender"
        return play

    def _net(self, state, t, force=False):
        """The net's play, with the unit detector's names: a spell worth its elixir nowhere (spell_worth: SPELL_NEEDS
        troops it kills, or CRIPPLE_NEEDS it leaves all but dead on our half) is hidden from it (half our defensive spells landed on nothing, 2026-09-30), and a spell it plays
        goes where it catches the most. A frame the detector saw no one on hides them too, and a troop read as
        theirs but named like a card we played in the last 20 s doesn't count (spell_units)."""
        units = getattr(state, "units", None) or []
        if not units and not getattr(state, "named", False):  # no detector: nothing to check a spell against
            return self.learned.decide(state, t, force)
        units = spell_units(units, getattr(state, "our_cards", None), t)
        hand = [None if c and base(c) in SPELL_KILLS and self.rules.worth(base(c), units, t) is None else c
                for c in state.hand]  # a spell's target seen on looks SPELL_CONFIRM s apart, not one misread
        play = self.learned.decide(replace(state, hand=hand), t, force)
        if play and (card := base(state.hand[play.slot])) in SPELL_KILLS:
            tile, names = spell_worth(card, units)
            if spell_catch(card, play.tile, units, names) < spell_catch(card, tile, units, names):
                play = Play(play.slot, tile)
        return play


class Hybrid:
    """The deck's rule brain decides when to play, the learned brain what and where: the net alone barely knows when
    (play-vs-wait from one snapshot is near chance) but picks the card and tile better than the rules."""

    def __init__(self, rules, learned):
        self.rules, self.learned = rules, learned

    def new_battle(self, t):
        self.learned.new_battle(t)

    def decide(self, state, t):
        if (play := self.rules.decide(state, t)) is None:
            return None
        if (net := self.learned.decide(state, t, force=True)) is None:
            return play
        if not state.threats:
            return net
        # ponytail: defending, the net picks only the card and the rule brain's tile stays (the first model sent every
        # card to one bridge and lost a tower that way). Try without this once a model trained on the full run exists.
        tile_ok = strict_tiles(state.hand[net.slot], getattr(state, "towers", None) or {}, self.learned.cards)
        if base(state.hand[play.slot]) == getattr(self.rules, "TANK_KILLER", None) or not tile_ok[play.tile[::-1]]:
            self.learned.overruled()  # its card stays in hand: no refused tile
            return play  # a tank always gets the tank killer (user's rule); a card that can't go there: the rule's play
        return Play(net.slot, play.tile)
