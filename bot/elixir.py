"""The opponent's elixir, counted from their plays (docs/elixir-counting.md). Their bar is hidden in a live 1v1,
so the count starts where the game does, 5 elixir, adds what the game gives back (1 every 2.8 s, twice that from
2:00, three times from 4:00, never past 10) and takes off each card they play. An estimate, not a bound: a play the
eyes miss leaves it too high; a card cheaper than the UNKNOWN average, or a clock misread as theirs, too low."""
from collections import Counter

START, CAP = 5.0, 10.0
RATE = 1 / 2.8  # elixir a second in regular time
PHASES = ((240.0, 3), (120.0, 2), (0.0, 1))  # from this battle second on, the rate is this many times RATE
UNKNOWN = 3.5  # the cost of a card the eyes did not name: the decks' average
LOW, FULL = 3.0, 9.0


class OpponentElixir:
    def __init__(self, costs):
        self.costs = costs  # card name -> (elixir, type), as bot.brain.load_cards gives it, or name -> elixir
        self.new_battle(0.0)

    def new_battle(self, t=0.0):
        self.start, self.t, self.elixir, self.leaked, self.plays = t, t, START, 0.0, []

    def update(self, t):
        """Add what the game regenerated since the last update, phase by phase, never past the cap."""
        t = max(t, self.t)  # a time before the last one (a play reported late) gives nothing, and takes nothing back
        a, b = self.t - self.start, t - self.start
        for since, times in PHASES:
            lo = max(a, since)
            if lo < b:
                self.elixir += (b - lo) * RATE * times
                b = lo
        self.leaked += max(0.0, self.elixir - CAP)
        self.elixir, self.t = min(self.elixir, CAP), t

    def played(self, t, card=None):
        """They played `card` at `t` (None: a play the eyes saw but could not name)."""
        self.update(t)
        cost = self.costs.get(card, UNKNOWN) if card else UNKNOWN
        cost = float(cost[0] if isinstance(cost, tuple) else cost)
        self.plays.append((t, cost))
        self.elixir = max(0.0, self.elixir - cost)

    def advantage(self, ours):
        """What we hold (`ours`, read from our bar) over what they are counted to hold."""
        return ours - self.elixir

    def spent_since(self, t):
        """What they spent from the moment `t` on (the loop's clock, as `played` got it)."""
        return float(sum(c for pt, c in self.plays if pt >= t))

    def trade(self, t, ours):
        """The exchange since `t`: what they spent minus what we spent (`ours`). Positive is ours, once the exchange
        is settled (their troops gone, ours standing): a 3-elixir Knight that beats their 4-elixir Musketeer is +1."""
        return self.spent_since(t) - ours

    @property
    def low(self):
        return self.elixir <= LOW

    @property
    def full(self):
        return self.elixir >= FULL


class TheirDeploys:
    """Their plays from the deploy clocks the eyes see (State.clocks: (x, y) tiles, with a third value when the
    eyes read the clock's colour: their clock is red, ours blue). Every deploy, ours or theirs, shows a clock over
    the spot for about 1.5 s. A clock is followed while it shows: seen again within SAME tiles of where it was,
    within SAME_FOR seconds or on one of the last two looks less than SHOWS ago (missed looks, a slow loop, a tile of
    jitter), it is the same one; a clock beside it (each is matched once) or on its spot after it went is another
    card, a tank's support. Its side is what most of its looks say once it has shown SURE_FOR seconds: our blue
    clock reads red on its first frame and on its pulse a second later. Without the colour, a look says ours when
    we tapped within NEAR tiles of it in the last OURS_FOR seconds. The count takes the decks' average for each; the
    card is named after, for `cards` (their deck as it shows): the unit most seen within NAME_NEAR tiles of its spot,
    not read as ours, while its clock shows and NAME_AFTER seconds on (the troop lands as the clock goes). The side
    model alone reads a third of our troops as theirs; at their red clock the troop is theirs."""

    OURS_FOR, NEAR = 4.5, 2
    SAME_FOR, SAME, SHOWS, SURE_FOR = 0.6, 1, 1.5, 0.35  # s, tiles, s, s (the 5th look at 10 a second)
    NAME_NEAR, NAME_AFTER = 1, 1.5  # tiles, s

    def __init__(self, count):
        self.count = count
        self.new_battle(0.0)

    def new_battle(self, t=0.0):
        self.count.new_battle(t)
        self.ours, self.seen, self.looks = [], [], 0  # (t, x, y): our taps; the clocks showing, as dicts
        self.naming, self.cards = [], Counter()  # their deploys being named; card -> their deploys named so

    def our_play(self, t, tile):
        self.ours.append((t, *tile))

    def look(self, t, clocks, units=()):
        """The clocks (and units) on this frame -> how many deploys of theirs this look made sure of; the count takes
        each, and what the game gave back since the last look."""
        self.count.update(t)
        self.looks += 1
        now = {}
        for x, y, *colour in clocks:
            red = colour[0] if colour else not any(
                t - pt <= self.OURS_FOR and abs(x - px) <= self.NEAR and abs(y - py) <= self.NEAR
                for pt, px, py in self.ours)
            now[x, y] = now.get((x, y), False) or red
        showing = [c for c in self.seen
                   if t - c["t"] <= self.SAME_FOR or (self.looks - c["look"] <= 2 and t - c["t"] <= self.SHOWS)]
        off = lambda xy, c: max(abs(xy[0] - c["x"]), abs(xy[1] - c["y"]))  # noqa: E731
        seen, new = [], 0
        for (x, y), red in sorted(now.items(), key=lambda kv: min((off(kv[0], c) for c in showing), default=99)):
            near = [c for c in showing if off((x, y), c) <= self.SAME]
            c = min(near, key=lambda c: off((x, y), c)) if near else {"first": t, "n": 0, "red": 0, "counted": False}
            if near:  # the same clock: the nearest one showing, exact spots first
                showing.remove(c)
            c.update(t=t, look=self.looks, x=x, y=y, n=c["n"] + 1, red=c["red"] + red)
            if not c["counted"] and t - c["first"] >= self.SURE_FOR and 2 * c["red"] > c["n"]:
                c["counted"] = True
                self.count.played(t, None)
                new += 1
                self.naming.append(c)
            seen.append(c)
        self.seen = seen + showing
        for c in list(self.naming):
            if t - c["t"] > self.NAME_AFTER:
                self.naming.remove(c)
                if names := c.get("names"):
                    self.cards[names.most_common(1)[0][0]] += 1
                continue
            c.setdefault("names", Counter()).update(
                u.name for u in units
                if not u.ours and max(abs(u.x - c["x"]), abs(u.y - c["y"])) <= self.NAME_NEAR)
        return new
