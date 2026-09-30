# Opponent Elixir Count Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The bot knows, within an elixir or so, how much the opponent holds and what each exchange cost both sides, so its brains can attack when they are low, hold when they are full, and counter-push after a won trade.

**Architecture:** `bot/elixir.py` counts their elixir from their plays the way players do (5 at the start, the game's regeneration by phase, never past 10, minus each card's cost; a missed play leaves the count high, so it is a ceiling) and keeps their spending for the trade of an exchange. Their plays come from the deploy clocks the unit detector already sees on every live frame (`UnitEyes.clocks`): a clock that is not next to one of our own recent taps is a deploy of theirs. The loop feeds the count, puts it on the `State` for the brains, logs it with every play, and the watch window shows it. Which brain uses it, and how, is decided on live matches.

**Tech Stack:** Python 3.12, the repo's plain-assert `test_*.py` modules; polars for the replay check (installed).

**Spec:** `docs/elixir-counting.md` (the research note: the rules, how players count, trades and the advantage, what our data says, how it fits the bot, how to check it). The user's brief: "both start the same; if I spend 3 and my opponent spends 4 and my troop wins his, I am ahead". The final goal is a human opponent in a friendly match.

## Global Constraints

- Lines at most 120 characters; comments and docstrings in plain words, like the rest of the repo.
- No new dependency.
- The count is an estimate (a missed play leaves it high, a card cheaper than 3.5 low; "a ceiling" until the final
  review): never let a brain treat it as exact when deciding to spend everything.
- Commits carry no AI attribution.

## Review Focus

- A clock of ours the loop did not tap itself (`--watch` mode never taps: every clock is theirs then; a human playing the bot's account by hand: their taps are unknown to the loop and would count as the opponent's). The watch window shows the count, so a person sees it drift; noted in the README.
- Two clocks of theirs within 2 tiles inside 2 s (a support card behind a tank): counted once. The count is a ceiling either way; noted in the docstring. (Final review I3: they were merged, and
  chained; since commit b9a8c35 each clock is matched once within a tile, so the support counts as its own play.)
- A deploy of theirs the detector never boxed as a clock: missed, the count stays high (the ceiling).
- Overtime: the count's phases are battle seconds from the loop's battle start; a battle that starts late in the loop's eyes (the first battle frame missed) shifts them. The loop's battle start is the first battle frame it reads, within a second of "FIGHT!".
- A card cost missing from `data/cards/_reference/cards.json` (a new card): `recording/elixir_replay.py` carries the 13 derived costs; the live count takes the decks' average for a play it cannot name anyway.

---

### Task 1: The count

**Files:**
- Create: `bot/elixir.py`
- Test: `tests/test_elixir.py`

**Interfaces:**
- Produces: `OpponentElixir(costs)` with `new_battle(t)`, `update(t)`, `played(t, card=None)`, `advantage(ours)`, `spent_since(t)`, `trade(t, ours)`, `elixir`, `leaked`, `plays`, `low`, `full`; the constants `START, CAP, RATE, PHASES, UNKNOWN, LOW, FULL`.

- [x] **Step 1: Write the failing tests** (`tests/test_elixir.py`): the start at 5, one elixir every 2.8 s, the cap and the leak, a named play, an unnamed play at the decks' average, the floor at 0, `advantage`, `low` / `full`; the rate doubling at 2:00 and tripling at 4:00 across a phase boundary; a new battle starting the count and its clock again; `spent_since` and `trade` of an exchange.
- [x] **Step 2: Run them to see them fail**: `ModuleNotFoundError: No module named 'bot.elixir'`.
- [x] **Step 3: Implement** `bot/elixir.py` as in the Interfaces.
- [x] **Step 4: Run the tests: all pass**: `.venv/Scripts/python.exe -m tests.test_elixir`.

---

### Task 2: The check on replays

**Files:**
- Create: `recording/elixir_replay.py`
- Test: `tests/test_elixir.py` (one more test)

**Interfaces:**
- Consumes: `OpponentElixir`; `data/il_replay/actions/*.parquet` (columns `replay_tag, event_index, kind, side, card_key, time_seconds`).
- Produces: `key(name)` (one key for `P.E.K.K.A` and `pekka`), `costs_by_key(cards)`, `replay(plays, cards) -> (plays counted, plays the count could afford)`; CLI `python -m recording.elixir_replay [--matches N]`.

- [x] **Step 1: Write the failing test**: `key` folds the names; a four-play match gives (4, 3): the second Giant is not affordable, an ability is checked at its guessed cost (2; "never unaffordable" until the final review, which the code never did).
- [x] **Step 2: Run it to see it fail**: `ModuleNotFoundError: No module named 'recording.elixir_replay'`.
- [x] **Step 3: Implement**; the 13 newer cards' costs from the note in `NEWER`; an ability at 2.
- [x] **Step 4: Run the tests: all pass.**
- [x] **Step 5: Run the check**: 300 matches, 22,377 plays: **94.7% affordable strictly, 98.8% within one elixir**; a clock shift of up to 3 s or a start at 6 moves the strict rate only to 97% (the shortfalls are the tick, abilities, Elite Barbarians and Three Musketeers at the bar's top, the Collector). Recorded in the note.

---

### Task 3: Their plays from the clocks, live

**Files:**
- Modify: `bot/units.py` (`UnitEyes.clocks`, `_tile`), `bot/eyes.py` (`State.clocks`, `State.their_elixir`), `bot/elixir.py` (`TheirDeploys`), `bot/loop.py` (the wiring, the play log's `theirs`, the watch text)
- Test: `tests/test_elixir.py` (`TheirDeploys`), `tests/test_bot.py` (the unit reader's clocks through the eyes; the loop's count on the state)

**Interfaces:**
- Produces: `UnitEyes.clocks: [(x, y)]` tiles of the clock boxes on the last frame; `State.clocks`, `State.their_elixir`; `TheirDeploys(count)` with `new_battle(t)`, `our_play(t, tile)`, `look(t, clocks) -> new deploys of theirs` (`OURS_FOR 4.5 s, CLOCK_FOR 2.0 s, NEAR 2 tiles`); `Loop.their`; the play log's `theirs` field.

- [x] **Step 1: Write the failing tests**: a clock on their half counts once across frames and again after it is gone; our own clock a tile from our tap within 4.5 s does not; a new battle resets. The unit reader puts the clock's centre on a tile and leaves it out of the units; the eyes carry it on the state. The loop: our play at the start, our clock twice, theirs twice, one play counted; the count on the state at 5, then regenerating, then minus their play.
- [x] **Step 2: Run them to see them fail**: `ImportError: TheirDeploys`, `AttributeError: 'UnitEyes' object has no attribute 'clocks'`, `AttributeError: 'Loop' object has no attribute 'their'`.
- [x] **Step 3: Implement.** The count regenerates on every look, not only at plays (the first loop run showed the state's number frozen between plays).
- [x] **Step 4: Run the tests: all pass**: `tests.test_bot` 49, `tests.test_elixir` 6, and the whole suite.
- [x] **Step 5: Commit.**
- [x] **Step 7: The clock's colour** (2026-09-30, 01:00): their deploy clock is red, ours blue (measured on the
  recordings: red minus blue on the face -86 to -23 on ours, +22 to +180 on theirs). `UnitEyes.clocks` carries the
  flag as a third value, `TheirDeploys` takes a red clock as theirs and a blue one as ours whoever tapped, and keeps
  the tap rule only for a clock without the flag. So the count also works in `--watch` and when a human plays the
  bot's account by hand.
- [x] **Step 6: The path offline**, on two recorded matches through the live eyes (2 frames a second, the first
  fine-tuned detector, our plays from the play log): `bot_20260929_204025` (214 s) 223 clock boxes, our 35 plays,
  their deploys counted 28, the count 5.0 -> 1.9 (1:00) -> 0.0 (2:00) -> 9.8 (3:00); `bot_20260929_212335` (165 s)
  132 clock boxes, our 22 plays, theirs 15, the count 5.0 -> 6.7 (1:30) -> 10.0 (2:30). Plausible against what a
  3-minute match holds (25-35 plays a side); the truth would need a replay with their bar on screen (the note's
  "How to check it": the user's 4 replay recordings).
  Redone after the final review, on every frame (the loop's 10 a second) with the colour (scratchpad
  `live_count.py`, `runs/elixir/live_count.log` and `live_count_votes.log`): look by look, the old rule counted 58
  and 38 deploys of theirs and the first fix of I3 90 and 61, because our own blue clock reads red on its first
  frame (one or two) and on its pulse a second later; with a clock's side the majority of its looks, 32 and 16, and
  16 is exactly the red clocks `bot_20260929_212335` holds (counted by hand from scratchpad `clock_dump.py`). The
  count on that match: 5.0 -> 5.5 (1:00) -> 8.7 (2:00) -> 9.8 (the end).

---

### Task 4: Who uses the count (after live matches)

Not built here: the choice needs a few matches with `--watch` to see the count against a human's or the AI's play, then the user's call. The candidates, from the note and the guides:

- The rule brain's opening: hold the 8-elixir Giant push while `state.their_elixir >= 9` (they have the full answer); go when `<= 3` and we have 6+ (they cannot answer for 8 s).
- The counter-push: push only when `their.trade(t0, ours) >= 0` for the exchange that just ended (our survivors on our half already gate it).
- The learned brain: one more scalar in the encoder, and the lessons carrying the pro's opponent's elixir (both players' clocks are in the footage): the input the net lacks most for **when** to play.
- A card name for their plays: the tag reader from the note (the "Fireball lvl 3" popup over a deploy), or the fine-tuned detector's class at the clock, turns the decks' average into the real cost.

---

## Out of scope, noted

- 2v2 and the special modes' rates.
- The Elixir Collector, the Elixir Golem and the Mirror: the count does not know them; the note has the numbers.
