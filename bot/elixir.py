"""The opponent's elixir, counted from their plays (docs/elixir-counting.md). Their bar is hidden in a live 1v1,
so the count starts where the game does, 5 elixir, adds what the game gives back (1 every 2.8 s, twice that from
2:00, three times from 4:00, never past 10) and takes off each card they play. A play the eyes miss leaves the
count too high, so it is a ceiling: what they hold at most, the safe side for "can they answer this?"."""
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
        """What we hold (`ours`, read from our bar) over what they hold at most."""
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
    the spot for about 1.5 s. Without the colour, a clock is ours when we tapped within NEAR tiles of it in the last
    OURS_FOR seconds. A clock of theirs is counted once (a clock seen within NEAR tiles in the last CLOCK_FOR
    seconds is the same one, still showing). The card is not read: the count takes the decks' average."""

    OURS_FOR, CLOCK_FOR, NEAR = 4.5, 2.0, 2

    def __init__(self, count):
        self.count = count
        self.new_battle(0.0)

    def new_battle(self, t=0.0):
        self.count.new_battle(t)
        self.ours, self.seen = [], []  # (t, x, y): our taps; the clocks seen

    def our_play(self, t, tile):
        self.ours.append((t, *tile))

    def look(self, t, clocks):
        """The clocks on this frame -> how many new deploys of theirs they show; the count takes each, and what the
        game gave back since the last look."""
        self.count.update(t)
        new = 0
        for x, y, *colour in clocks:
            theirs = colour[0] if colour else None
            if theirs is False or (theirs is None and any(
                    t - pt <= self.OURS_FOR and abs(x - px) <= self.NEAR and abs(y - py) <= self.NEAR
                    for pt, px, py in self.ours)):
                continue
            same = any(t - st <= self.CLOCK_FOR and abs(x - sx) <= self.NEAR and abs(y - sy) <= self.NEAR
                       for st, sx, sy in self.seen)
            self.seen.append((t, x, y))
            if not same:
                self.count.played(t, None)
                new += 1
        return new
