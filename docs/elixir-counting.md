# Counting the opponent's elixir

Research note, 2026-09-29. The opponent's elixir bar is hidden in a live 1v1 (it shows only in replays and when
spectating), so a bot has to count it the way good players do. This note has the game's rules, how players count,
what the existing tools do, what our own data says a counter can achieve, and how it would fit this bot.

## The rules of the game

- Both players start a battle with **5 elixir** and hold at most **10**.
- Elixir regenerates continuously, **1 every 2.8 s** (0.357/s). From **2:00 elapsed** (the last minute of regular
  time) it is doubled, 1 every 1.4 s; from **4:00 elapsed** (the second minute of overtime) it is tripled, about
  1 every 0.93 s. Overtime only happens when the crowns are level after 3:00.
- Anything regenerated past 10 is **leaked** (RoyaleAPI reports it per player as "elixir leaked").
- 2v2 regenerates 30% slower (3.6 / 1.8 / 1.2 s); the Infinite Elixir mode 7x faster (0.4 s).
- Both players regenerate at the same rate. So the **difference** between the two bars changes only when
  someone spends or leaks: that's what makes counting possible from the plays alone.

Sources: the Clash Royale Wiki's Elixir page; hasty-cr's simulator uses the same constants (`sim/match.py`,
`scripts/brain/economy.py`: "elixir regenerates every 2.8s, halving to 1.4s at 2:00 and about 0.9s at 4:00").

## How players count

From RoyaleAPI's coltonw83 guide and the usual guides (Playbite, Sportskeeda, Ian77):

1. Start both at 5. Every time the opponent plays a card, subtract its cost; add the regeneration back at the
   same rate as yours. In practice players track the difference: "I spent 3 on their 5, I'm +2".
2. Rules of thumb that fix the count: a card played **at the back** means they were at or near 10 (nothing to
   defend, spending to avoid a leak); a spell thrown **late** (Arrows a few seconds after your Goblin Barrel) means
   they were short when the Barrel landed (at 3 when the Arrows came); **no answer** to a push means they are
   low; a **big play right after yours** means they had it saved.
3. Track their **cycle**: 8 cards, 4 in hand; after 4 plays the first card is back in hand, so from the fifth play
   on you know what they hold and what they can afford.
4. Use it: attack when they are low (they can't answer), hold when they are at 10 (whatever you place, they have
   the full answer), and never let yourself leak while they don't.

## What the existing tools do

- The counters people use are **manual**: elixircounter.com, `chrischae2020/elixir-counter`,
  `k3ntako/Clash-Royale-Elixir-Counter`, `xmauricioo/elixir-counter` (tap the card they played, it does the
  arithmetic and regeneration), `NezarAli/ElixirCounter` (an Android app that also fetches their deck and tracks
  the rotation), `MatthiasLing/clashCounter` (say the troop's name out loud).
- `JustinAngara/Clash-Royale-Enemy-Elixir-Tracker` (MIT) reads the **elixir bars** off a BlueStacks window with
  OpenCV colour filtering and shows a "winning status" from the difference. That needs the opponent's bar on
  screen, so it is for replays and spectating, not a live 1v1.
- `AmarSaini/Clash-Royale-AI-Card-Tracker` (Apache-2.0) trains two CNNs to predict the opponent's deck, cycle and
  current elixir live from the screen; the README gives neither the inputs nor the accuracy (the code is "not
  commented very well", a report is referenced).
- The bots don't do it: hasty-cr withholds the opponent's elixir from its agent as "not observable in the real
  game"; KataCR (wty-yy, MIT) reads only its own side (hand, elixir, time, units).

So a live counter that works from **what the opponent plays** is not something to copy; it has to be built.

## What our data says a counter can do

IL_Replay (`data/il_replay/`) has both players' plays with the time and card for 252,238 matches, and
RoyaleAPI's leaked elixir per player. A counter that sees only the plays (5 at the start, the regeneration above,
minus each card's cost, capped at 10) run over 300 matches, 25,554 plays:

- **98.1% of plays are affordable by the count** (the elixir it holds for the player is at least the card's
  cost); 98.9% when neither deck has an Elixir Collector, an Elixir Golem or a Mirror, the three cards that
  change elixir outside the rules (a Collector makes elixir, a killed Elixir Golem gives it to the other player,
  a Mirror costs one more than the copied card). The rest is the champions' abilities (1-3 elixir, costs guessed)
  and the 20 Hz tick.
- The counter's leaked total is at or below RoyaleAPI's in 87% of player-sides (it stops at the last play,
  RoyaleAPI counts to the end).
- 13 cards newer than `data/cards/_reference/cards.json` had no cost; derived from IL_Replay's deck averages
  (8 x average minus the seven known cards, the mode over thousands of decks): Berserker 2, Vines 3,
  Goblinstein 5, Void 5, Boss Bandit 6, Spirit Empress 6, Goblin Curse 2, Little Prince 3, Ronin 5, Suspicious
  Bush 2, Goblin Demolisher 4, Rune Giant 4, Goblin Machine 5. RoyaleAPI's published `cards.json` (119 cards) is
  older than these too.

So: **knowing each opponent play (card and moment) gives their elixir almost exactly.** The problem is entirely
in seeing the plays.

## What the bot can see live

1. **Our own elixir**: read from the bar (`src/vision/elixir_detector.py`), within about half an elixir.
2. **The opponent's plays.** Every deployment, ours and theirs, troop or spell, shows a **name tag** ("Fireball
   lvl 3") over the spot for about a second. The tag finder in `recording/lessons.py` already finds them on the
   pro footage and on BlueStacks (they show on the lesson sheets and on our own match strips). A tag gives the
   moment and the place of a play; it doesn't read the name.
3. **The name of the play**, three ways:
   - the unit detector names the troop that appears there (`bot/units.py`, 201 classes with spells and
     buildings); on BlueStacks the names are unreliable until it is fine-tuned on our frames (plan Task 4b);
   - a **tag reader**: a small classifier from the tag's crop to the card name, trained on what we already have:
     200,000+ tagged plays in `data/plays` where the name is known from the hand. Same recipe as the card model
     (`src/training/train_cards.py` on crops), no OCR package needed. The font is the game's own, only the size
     varies with the layout;
   - their deck, once known (a friendly against a known deck, or the first 8 plays), pins the cost of every
     later play through the cycle.
4. **The battle clock**: the loop's `battle_start` (from "FIGHT!"); the phase changes at 2:00 and 4:00 elapsed.
   The HUD's "Time left" isn't read yet; the clock is enough.

## Trades and the advantage

What the guides say (the wiki's Elixir page, Sportskeeda's positive-trades guide, ClashDecks' Elixir Management
101, olagg.io's and gamingpromax's management guides, RoyaleAPI's coltonw83 counting guide), and what the user
put in one sentence: both start the same, so if I spend 3 and they spend 4 and my troop wins, I am ahead.

- Both players get the same elixir back, so **the advantage is the difference in what was spent**, weighed by what
  the spending achieved. It starts at 0 and moves only when someone spends or leaks.
- A **trade** is one exchange: the elixir they put on it against what we put on it. Their 4-elixir Musketeer
  killed by our 3-elixir Knight is +1 for us; Arrows (3) on a Minion Horde (5) is +2; Fireball (4) on a Skeleton
  Army (3) is -1; a 3-elixir Tornado that drags a 4-elixir Hog Rider to the King Tower is +1. A trade is settled
  when our troop wins and stands, or theirs never reached the tower.
- A negative trade can still be right: a defender left at full health that threatens a counter-push (a Bowler
  on a Battle Ram is -1, but the Bowler walks on), or chip damage taken to keep elixir for the real push.
- **Counter-push**: the surviving defenders plus one card behind them; that is how a positive trade turns into
  tower damage. The rule brain's counter-push (2026-09-29) already waits for our survivors on our half.
- **Punish**: right after a big play of theirs (8+ elixir, a Golem at the back) they sit at 0-2 for seconds:
  attack the other lane. A cheap cycle card from them for no reason (an Ice Spirit) also says they are low.
- **Reserve**: keep 2-4 elixir back for the unexpected; never sit at 10 (a leak is a trade lost for nothing).
- **Fixing the count**: a card played at the back right after a reset means 10; a spell that comes late means
  they had exactly its cost; no answer to a push means they had none.

For the bot (`bot/elixir.py`, 2026-09-30): `OpponentElixir` counts their elixir from their plays (`played`) and
keeps their spending (`spent_since(t)`); the loop knows our own plays; `trade(t, ours)` is their spend since `t`
minus ours, the sign of the exchange. The detector's units say when it is settled: ours still standing after
theirs are gone. The final goal is a human opponent in a friendly match, and humans play exactly on this:
they punish a leak, they attack when the bot is low, they see a bot that never spends on spells or a tank killer.

## How it would fit the bot

`bot/elixir.py`, `OpponentElixir`:

- `new_battle(t)`: 5.0.
- `update(t)`: add the regeneration for the phase since the last update, cap at 10 (and note when the cap was
  hit: a leak, so the count is exact again at 10).
- `played(t, card)`: subtract the card's cost (an unknown card: the deck's average, 3.5 when nothing is known; an
  ability 1-3). A play the eyes missed leaves the count too high; a card cheaper than the 3.5 average, or a
  clock misread as theirs, leaves it too low. So it is an **estimate**, not a bound (the first version called it a
  ceiling; the review of 2026-09-30 showed the cheap-deck side: a human's cycle deck averages under 3.5).
- `advantage(ours)`: ours minus the estimate; `they_are_low = estimate <= 3`, `they_are_full = estimate >= 9`.

Where the rules would use it: a Giant at the bridge when they are low and we have 6+ (they can't answer for
8 s); hold the 8-elixir opening while they sit at 10 (they have the full answer); spend on defence in proportion
to what they still have left to add to the push. The learned brain gets it as one more scalar; and the lessons
could carry the pro's opponent's elixir too (both players' tags are in the footage), which is the input the net
lacks most for **when** to play: pros time on the opponent's elixir, and the net's timing is near chance today.

## How to check it before trusting it

- The arithmetic: `python -m recording.elixir_replay` (IL_Replay, both sides' plays). 2026-09-30, 300 matches,
  22,377 plays: **94.7% affordable by the count strictly, 98.8% within one elixir** (the rest: the 20 Hz tick,
  the champions' abilities at a guessed 2, Elite Barbarians and Three Musketeers right at the bar's top, the
  Elixir Collector). Shifting the clock by up to 3 s or starting at 6 moves the strict rate only to 97%, so the
  count keeps the game's rules: 5 at 0:00.
- The vision: footage where the **opponent's bar is visible**: the user's 4 replay recordings (1080x2340) and the
  8 YouTube replays of group A, both with `ui.enemy` in their settings. Run the tag finder and the detector over
  them, count, and compare with the bar read frame by frame: the error of the live counter, in elixir.
- Live: the 12 spectator-style replays cover the general case; on BlueStacks, the bot's own matches with the
  play log (`bot_<time>.jsonl`) give our side's ground truth for the tag reader.

## Effort

The counter with its tests: a day. The tag reader (crops from the lessons, a training run, a check on the
replays): one to two days. Wiring it into the rules and the lessons: a day. It sits after M3's live test of the
learned brain; the biggest payoff may be the lessons carrying the opponent's elixir for the net's timing.
