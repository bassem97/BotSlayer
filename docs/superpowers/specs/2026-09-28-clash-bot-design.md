# Clash bot: design

Status: agreed in chat 2026-09-27/28, section by section. Implementation starts with milestone M1 (its own plan).

## Goal

A bot that plays Clash Royale by itself in BlueStacks on the user's PC: reads the screen, decides which card to
play and where, taps, and starts the next match. It learns how to play from recorded matches of good players
(`data/matches`, ~5,900 clips), not from its own games at first.

Where it plays: the user's private server (a bot-testing community, per the user), Training Camp, and friendly
battles with people who know. Not built or tuned for the official ladder against strangers.

Success, in order: M1 plays whole matches without help (badly); M3 plays sensibly with the learned brain and beats
the rule brain's win rate over a batch of matches.

## Decisions (from the user)

| Topic | Decision |
|---|---|
| Where the game runs | BlueStacks, instance "BlueStacks App Player" (Pie64), portrait 1440x2560, ADB on port 5555 |
| Between matches | The bot also starts the next match (result screen -> OK, menu -> Battle) |
| Deck | The account's starter deck now (Knight, Archers, Minions, Arrows, Fireball, Giant, Mini P.E.K.K.A, Musketeer); any deck later |
| How the brain learns | Per card, from all matches (not one fixed deck): route 1, straight from the screen |
| Own matches | Recorded from day one; learning from opponents and from wins/losses are later stages |

## Architecture

New package `bot/`, one job per part, each testable alone:

| Part | Job |
|---|---|
| `bot/screen.py` | Live frames from BlueStacks, >= 10 fps. `adb screencap` takes 0.8 s, too slow. Candidates, chosen in M1 by measurement: `adb exec-out screenrecord` H.264 stream decoded by ffmpeg (works with the window covered; restarts every 180 s), or capturing the BlueStacks window (Win32/Windows Graphics Capture; a plain screen grab needs the window uncovered). |
| `bot/eyes.py` | Frame -> state: hand (4 + next), elixir, arena image, tower health, units on the arena (name, tile, ours, air, tank: `bot/units.py`, YOLO detector + side model), screen type (battle / result / menu / other). Reuses `src/vision` with a BlueStacks layout (`settings_bluestacks.yaml`, fitted with `recording.fit_layout` from a recorded BlueStacks battle). Screen type: `match_hud_visible` for battle; image templates of the result screen's OK and the menu's Battle button. |
| `bot/brain.py` | State -> `Play(slot, tile_x, tile_y)` or `Wait`. One interface, two brains: `RuleBrain` (M1) and `LearnedBrain` (M3). |
| `bot/hands.py` | `adb shell input tap`: the card, then the arena point (tile -> screen pixels through the layout's arena box). |
| `bot/loop.py` | battle -> eyes -> brain -> hands; result -> tap OK; menu -> tap Battle; other -> wait. Saves every match to `data/bot_matches/`. |

Safety, from the first version: F12 stops the bot at once; `--matches N` limit; `--watch` mode draws what the bot
would tap on the live frames and never taps. Illegal actions are masked before the brain chooses: cards it can't
afford, troops on tiles the game forbids (the opponent's half until one of their towers falls). Spells anywhere.

Defence, added to M1 on the user's request: `eyes` finds enemy troops on our half by their red level badges (a
white number; ours are blue) and flags tanks by a health bar >= 30 px; `RuleBrain` answers a tank with the Mini
P.E.K.K.A (never Arrows, waiting for its elixir: the user's rule), a group of 3+ with Arrows, of 2+ with Fireball,
anything else with the next defender in front of it. Since 2026-09-28 the threats come from the unit detector
once `models/units/best.pt` exists (air known: no ground-only spell on a flying group), the badges before that.

Timing per decision: capture ~100 ms apart, eyes ~50 ms (card model on the GPU), brain ~10 ms, two taps ~200 ms.

## Lessons from videos (M2)

One lesson = what a good player saw + what they did, extracted from each match clip:

- **Card played**: hand-change events (`src/game/event_detector.py`, existing).
- **Where**: the name tag the game shows at the drop spot ("Knight lvl.3") while the card is dragged and when it
  lands, for the recording player's troops and spells. Search ~1.5 s around the play for a new white text tag over
  the arena; its position -> one of the arena's 18x32 tiles. Tag-to-tile offset calibrated once.
  Probe on the bot's own recordings (the run log gives every play's tile; 3 matches, 67 plays): a tag = white
  text (HSV S <= 40, V >= 215) joined into a name line >= 30 px wide with a shorter "lvl.N" line centred below it,
  lasting 3-20 frames (0.3-2 s), not at the six princess-tower health labels (tiles x 4 / 14, rows 5.1, 7.4, 22.9:
  they flash like tags when hit). Found for 81% of plays; the tag's name line sits (-0.36, -2.68) tiles from the
  tile's centre, and 92% are within one tile after that offset. The bot taps, so its tag appears at the drop spot;
  a video player drags, so the tag follows the finger: take its last position before the card leaves the hand.
  Built as src/game/tags.py + recording/lessons.py (plan docs/superpowers/plans/2026-09-28-m2-lessons.md). Gate on
  the pilot (68 clips, 2 per layout; 100 random plays checked by eye, 2026-09-28): the tile is right for 99 (the tag
  circled is the play's), the card name matches the tag for 86: the card model misreads some hand cards on some
  channels (Barbarian Barrel read as Goblins (Hero), Electro Wizard as Boss Bandit, Golden Knight as Royal Ghost,
  seen on the crops). Cause: 25 of cards.json's 120 base cards have no class in data/cards, so the model maps them
  to the nearest class it knows (Golem, Lava Hound, Electro Wizard, Golden Knight, Minion Horde, Barbarians, Giant
  Skeleton, Sparky, Electro Giant, Goblin Hut, Barbarian Hut, Mirror, Clone, Terry and the event "Super" cards),
  and some classes are thin (Elite Barbarians 5 crops, Night Witch 7, Skeleton Army 9, Witch 12, Giant 41).
  Before the full run: add those classes and retrain; the tags name the card played, so reading their text could
  label hand crops for it. Done 2026-09-28/29: the missing classes added (155), card model retrained (val 0.993);
  pilot v6 gate: tile 99/100, card 92/100: **PASS**.
- **What they saw**: arena image just before the play (downscaled), hand + next, elixir, match time and elixir
  multiplier, 6 tower healths, the opponent's recent plays: where and when from the red deploy stopwatch and the
  red level badges (the game shows no name tag for the opponent's plays, checked on the bot's own matches);
  their card identity needs troop recognition: done 2026-09-28 with a YOLO detector trained on wty-yy's
  Clash-Royale-Detection-Dataset (201 classes) and a 48 px ours/theirs crop classifier (`bot/units.py`); each lesson
  records the units seen (name, tile, ours) and the bot's threats know air from ground and tanks.
- **Waits**: moments with elixir to spend where the player didn't play, sampled as "wait" lessons.
- Per clip under `data/plays/`, resumable like the splitter.
- **Quality gate before training**: ~50 plays checked by eye on image sheets (tag boxed, tile marked); >= 90%
  within one tile, else the tag finder is fixed first.

Expected size: ~150,000 plays (+ waits). Per-card coverage of the starter deck in the current clips: Knight 1,412
matches, Fireball 745, Arrows 734, Archers 416, Minions 264, Mini P.E.K.K.A 204, Musketeer 154, Giant 129.
**Full run (2026-09-29): 6,618 clips, 262,003 plays (151,599 with a tile, 58%), 299,839 waits, 1.9 units seen per
lesson.** Starter deck plays: Knight 11,925, Arrows 3,492, Fireball 3,105, Archers 2,356, Musketeer 2,151, Minions
1,510, Giant 806, Mini P.E.K.K.A 764. A later check on Mohamed Light's clips (100 plays by eye): tiles 100/100,
cards 89/100, the misses the card model's (no Goblin Hut class, Magic Archer read as Miner); hands that read a card
twice (1.9% of lessons) are left out of training.

## Brain (M2-M3)

- Inputs: the board as unit planes on the 18x32 grid (ours / theirs x troop count, air, building; from the
  lessons' `units`), the idea taken from hasty-cr's observation, with the downscaled arena image as a fallback;
  hand + next as card identity + elixir cost + type (troop/spell/building, RoyaleAPI `cards.json`); elixir; match
  time and multiplier; tower healths; opponent's recent plays.
- Outputs: (1) wait / slot 1-4, (2) a score per arena tile (18x32) for the chosen card. Illegal choices masked
  before the choice (unaffordable cards, forbidden tiles), as the rule brains already do.
- Model: pretrained image backbone for the arena + small network for the rest, joined, two heads. Trained on the
  GPU (~1-2 h).
- Offline test on held-out videos before BlueStacks: card-choice agreement with the player, spot within 1 and 2
  tiles; against a random legal move and the rule brain; reported separately for the starter deck's cards.
- **Offline test, M2 done (2026-09-29):** trained on the full run (561,842 lessons; train 411,467, val 57,161; best
  of 10 epochs at epoch 4, val loss 5.733, val tile 0.075 exact / 0.227 within 1; `models/brain/best.pt`, logs
  `models/brain/train.log`, `eval.log`, `eval.json`). Test split: unseen videos, 25,716 plays, 29,346 waits.
  Card and tile scored with the brain forced to pick a card; play / wait = how often it plays by itself when the
  pro played, waits when the pro waited.

  | | card | card+tile ±1 | ±2 | starter card | starter card+tile ±1 | play | wait |
  |---|---|---|---|---|---|---|---|
  | learned | **0.353** | **0.073** | **0.107** | **0.251** | **0.035** | 0.509 | 0.727 |
  | rule brain | 0.037 | 0.003 | 0.004 | 0.149 | 0.016 | 0.103 | 0.933 |
  | random legal | 0.264 | 0.007 | 0.018 | 0.193 | 0.003 | 0.665 | 0.267 |

  On the 2,642 plays where the rule brain played: learned card 0.412 / card+tile ±1 0.093 vs the rule brain's
  0.359 / 0.028; on starter-deck cards the rule brain scores higher (card 0.701 vs 0.417, card+tile ±1 0.078 vs
  0.067), **but that is mostly the metric**: in a pro's mixed hand the starter card is the only card the rule brain
  knows how to play, so it is "right" whenever the pro played it (81% with one starter card in hand). On hands
  holding 3-4 starter cards, like the bot's own (128 plays, 144 waits: few, noisy): learned card 0.250 /
  card+tile ±1 0.033, rule brain 0.070 / 0.000, random 0.203 / 0.016. **PASS** (beats a random legal move
  everywhere, and the rule brain where it played). 16x more data than the 3,511-clip model moved card 0.332 ->
  0.353 and card+tile ±1 0.066 -> 0.073: the net is near what its inputs allow. Timing: it ranks play moments at
  AUC 0.697 (val), but played only when one card beat waiting (8.4% of the pros' plays); since 2026-09-29 it plays
  when playing at all is 40%+ likely (`LearnedBrain.PLAY_FROM`): the play / wait columns above (0.509 / 0.727).
- Optional prior, only if tile choice turns out weak: IL_Replay (`data/il_replay/jsonl`, 17.8M real plays with
  card, side, time and tile, no board) to pretrain the tile head. Local use only: no licence.
- Known gap: lessons are mostly high-level players, the bot plays low arenas. Arena-1-deck clips (Dan, Ian77,
  Sweaty Clash, JustAction) narrow it now; the bot's own recordings later.

## Prerequisites and known gaps

- Card model lacks the plain "Mini P.E.K.K.A" (only its Hero form): add the class before M1's rule brain relies
  on reading it.
- Layout quality: Ancient_Pros and the four Ian77 cut videos (one layout each: crop_game placed their panels
  differently) re-fitted by their magenta on all clips, elixir reads fine. Still broken: videoplayback (panel a third
  of a card off) and Nicolau_Teixeira (no bar found): 22 of 6,288 clips, left out of M2's lessons.
- A BlueStacks battle recording (user plays one; recorded with `adb shell screenrecord`) to fit the layout and
  capture the OK / Battle templates.

## Milestones

| | Result |
|---|---|
| M1 | `bot/` parts; watch mode on the live game; rule brain for the starter deck plays whole matches and starts the next; records matches |
| M2 | Lesson extraction + quality gate; brain trained; offline test |
| M3 | Learned brain in watch mode, then live; win rate vs rule brain |
| Later | Learn from opponents' plays in its own matches; then from wins and losses (needs thousands of matches) |

Each milestone gets its own implementation plan.

## Testing

Small runnable checks per part, like the existing `tests/test_smoke.py`: synthetic frames for screen-type and
state reading, tile -> tap coordinate maths, the legal-move mask, the loop's screen transitions with fake screen
and hands. Then watch mode on the live game, then live taps.

## Out of scope

Official ladder or ranked play against strangers; account creation or login (the user does it); anti-detection
of any kind; decks other than the starter deck until M3 works.
